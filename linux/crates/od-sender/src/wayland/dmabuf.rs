//! Capture of one Wayland output through `ext-image-copy-capture-v1` into
//! VA-API surfaces exported as dmabufs: the compositor copies each frame on
//! the GPU straight into a surface the encoder can take, with no readback
//! to the CPU. Prototype, used by `od-sender dev capture-test --dmabuf`.

use std::collections::HashMap;
use std::os::fd::BorrowedFd;
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use ffmpeg_next as ff;
use tracing::{debug, info, warn};
use wayland_client::protocol::{wl_buffer, wl_output, wl_registry};
use wayland_client::{Connection, Dispatch, QueueHandle, WEnum};
use wayland_protocols::ext::image_capture_source::v1::client::{
    ext_image_capture_source_v1, ext_output_image_capture_source_manager_v1,
};
use wayland_protocols::ext::image_copy_capture::v1::client::{
    ext_image_copy_capture_frame_v1, ext_image_copy_capture_manager_v1,
    ext_image_copy_capture_session_v1,
};
use wayland_protocols::wp::linux_dmabuf::zv1::client::{
    zwp_linux_buffer_params_v1, zwp_linux_dmabuf_v1,
};

use super::dispatch_with_timeout;
use crate::encoder::vaapi::{ExportedSurface, HwFrames, render_nodes};

/// Surfaces the compositor writes into, in turn.
const SURFACES: usize = 4;

/// DRM_FORMAT_XRGB8888 ('XR24'): B, G, R, X in memory, what a VA-API BGRX
/// surface exports as.
const DRM_FORMAT_XRGB8888: u32 = u32::from_le_bytes(*b"XR24");

#[derive(Default)]
struct SessionInfo {
    width: u32,
    height: u32,
    /// DRM fourcc -> modifiers the compositor can write.
    dmabuf_formats: HashMap<u32, Vec<u64>>,
    dmabuf_device: Option<u64>,
    done: bool,
    stopped: bool,
}

#[derive(Default)]
struct State {
    outputs: HashMap<u32, (wl_output::WlOutput, String)>,
    source_mgr:
        Option<ext_output_image_capture_source_manager_v1::ExtOutputImageCaptureSourceManagerV1>,
    capture_mgr: Option<ext_image_copy_capture_manager_v1::ExtImageCopyCaptureManagerV1>,
    dmabuf: Option<zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1>,
    session: SessionInfo,
    ready: bool,
    failed: Option<WEnum<ext_image_copy_capture_frame_v1::FailureReason>>,
}

/// One surface and the `wl_buffer` the compositor knows it by.
struct Target {
    surface: ExportedSurface,
    buffer: wl_buffer::WlBuffer,
}

impl Drop for Target {
    fn drop(&mut self) {
        self.buffer.destroy();
    }
}

fn wrap(
    dmabuf: &zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1,
    qh: &QueueHandle<State>,
    surface: ExportedSurface,
    width: u32,
    height: u32,
    allowed: &HashMap<u32, Vec<u64>>,
) -> Result<Target> {
    let d = surface.descriptor();
    if d.nb_layers != 1 {
        bail!("exported surface has {} layers, expected 1", d.nb_layers);
    }
    let layer = &d.layers[0];
    let modifier = d.objects[layer.planes[0].object_index as usize].format_modifier;
    let ok = allowed
        .get(&layer.format)
        .is_some_and(|mods| mods.contains(&modifier));
    if !ok {
        bail!(
            "compositor cannot write format {:#x} modifier {modifier:#x} (it offers {:?})",
            layer.format,
            allowed
                .get(&layer.format)
                .map(|m| m.iter().map(|x| format!("{x:#x}")).collect::<Vec<_>>())
        );
    }
    let params = dmabuf.create_params(qh, ());
    for (i, plane) in layer.planes[..layer.nb_planes as usize].iter().enumerate() {
        let obj = &d.objects[plane.object_index as usize];
        // SAFETY: the fd is owned by the mapped DRM frame inside `surface`,
        // which outlives this call.
        let fd = unsafe { BorrowedFd::borrow_raw(obj.fd) };
        params.add(
            fd,
            i as u32,
            plane.offset as u32,
            plane.pitch as u32,
            (obj.format_modifier >> 32) as u32,
            obj.format_modifier as u32,
        );
    }
    let buffer = params.create_immed(
        width as i32,
        height as i32,
        layer.format,
        zwp_linux_buffer_params_v1::Flags::empty(),
        qh,
        (),
    );
    params.destroy();
    debug!(
        "dmabuf target: format {:#x} modifier {modifier:#x}, {} plane(s), pitch {}",
        layer.format, layer.nb_planes, layer.planes[0].pitch
    );
    Ok(Target { surface, buffer })
}

/// Capture `output_name` for `duration` into exported VA-API surfaces and
/// report the frame timing. The surfaces are allocated on `node`, or the
/// first render node.
pub fn capture_test(
    output_name: &str,
    duration: Duration,
    node: Option<&Path>,
    encode: bool,
    save: Option<&Path>,
) -> Result<u64> {
    let conn = Connection::connect_to_env().context("connecting to Wayland")?;
    let mut queue = conn.new_event_queue::<State>();
    let qh = queue.handle();
    conn.display().get_registry(&qh, ());
    let mut st = State::default();
    queue.roundtrip(&mut st)?;
    queue.roundtrip(&mut st)?;
    let source_mgr = st
        .source_mgr
        .clone()
        .context("no ext_output_image_capture_source_manager_v1")?;
    let capture_mgr = st
        .capture_mgr
        .clone()
        .context("no ext_image_copy_capture_manager_v1")?;
    let dmabuf = st
        .dmabuf
        .clone()
        .context("compositor lacks zwp_linux_dmabuf_v1 v3+")?;
    let output = st
        .outputs
        .values()
        .find(|(_, n)| n == output_name)
        .map(|(o, _)| o.clone())
        .with_context(|| format!("no output {output_name}"))?;

    let source = source_mgr.create_source(&output, &qh, ());
    let session = capture_mgr.create_session(
        &source,
        ext_image_copy_capture_manager_v1::Options::empty(),
        &qh,
        (),
    );
    let deadline = Instant::now() + Duration::from_secs(5);
    while !st.session.done {
        if Instant::now() >= deadline {
            bail!("the compositor did not describe the capture session within 5 s");
        }
        dispatch_with_timeout(&conn, &mut queue, &mut st, Duration::from_millis(100))?;
    }
    let (width, height) = (st.session.width, st.session.height);
    info!(
        "session: {width}x{height}, dmabuf device {:?}, {} dmabuf formats, XRGB8888 modifiers {:?}",
        st.session.dmabuf_device,
        st.session.dmabuf_formats.len(),
        st.session
            .dmabuf_formats
            .get(&DRM_FORMAT_XRGB8888)
            .map(|m| m.iter().map(|x| format!("{x:#x}")).collect::<Vec<_>>())
    );
    if st.session.dmabuf_formats.is_empty() {
        bail!("the compositor offers no dmabuf capture for this output");
    }

    let node = match node {
        Some(n) => n.to_path_buf(),
        None => render_nodes()
            .into_iter()
            .next()
            .context("no DRM render node")?,
    };
    let bgrx = ff::format::Pixel::from(ff::ffi::AVPixelFormat::AV_PIX_FMT_BGR0);
    let frames = HwFrames::new(&node, width, height, bgrx)?;
    let mut targets = Vec::with_capacity(SURFACES);
    for _ in 0..SURFACES {
        let surface = ExportedSurface::new(frames.surface()?)?;
        targets.push(wrap(
            &dmabuf,
            &qh,
            surface,
            width,
            height,
            &st.session.dmabuf_formats,
        )?);
    }
    queue.roundtrip(&mut st)?;

    // With `encode`: convert each captured surface to NV12 on the GPU and
    // encode it, as the zero-copy pipeline would.
    #[cfg(feature = "zerocopy")]
    let mut pipeline = if encode {
        let mut conv = crate::encoder::gpu_convert::GpuConvert::new(&frames, width, height)?;
        let enc = crate::encoder::ffmpeg::FfmpegEncoder::new_vaapi_frames(
            conv.output_frames()?,
            width,
            height,
            crate::encoder::EncoderSettings {
                backend: crate::encoder::Backend::Vaapi,
                bitrate_bps: 20_000_000,
                max_fps: 60.0,
                threads: 1,
            },
        )?;
        Some((conv, enc))
    } else {
        None
    };
    #[cfg(not(feature = "zerocopy"))]
    if encode {
        bail!("--encode needs a build with the zerocopy feature");
    }
    let mut work_ms: Vec<f64> = Vec::new();
    let mut bytes = 0usize;
    let mut stream: Vec<u8> = Vec::new();

    let start = Instant::now();
    let mut next = 0;
    let mut n = 0u64;
    let mut last_ready = start;
    let mut intervals_ms = Vec::new();
    let mut copy_ms = Vec::new();
    while start.elapsed() < duration && !st.session.stopped {
        let t = &targets[next];
        let frame = session.create_frame(&qh, ());
        frame.attach_buffer(&t.buffer);
        frame.damage_buffer(0, 0, width as i32, height as i32);
        let asked = Instant::now();
        frame.capture();
        st.ready = false;
        st.failed = None;
        while !st.ready && st.failed.is_none() && !st.session.stopped {
            dispatch_with_timeout(&conn, &mut queue, &mut st, Duration::from_millis(250))?;
            if start.elapsed() >= duration {
                break;
            }
        }
        frame.destroy();
        if let Some(reason) = st.failed.take() {
            warn!("frame failed: {reason:?}");
            if matches!(
                reason,
                WEnum::Value(ext_image_copy_capture_frame_v1::FailureReason::BufferConstraints)
            ) {
                bail!("the compositor rejected the dmabuf");
            }
            continue;
        }
        if !st.ready {
            break;
        }
        let now = Instant::now();
        #[cfg(feature = "zerocopy")]
        if let Some((conv, enc)) = pipeline.as_mut() {
            let mut nv12 = conv.convert(targets[next].surface.surface())?;
            for e in enc.encode_surface(&mut nv12, n == 0, now)? {
                bytes += e.unit.annexb.len();
                if save.is_some() {
                    stream.extend_from_slice(&e.unit.annexb);
                }
            }
            work_ms.push(now.elapsed().as_secs_f64() * 1000.0);
        }
        let now = Instant::now();
        if n > 0 {
            intervals_ms.push((now - last_ready).as_secs_f64() * 1000.0);
        }
        copy_ms.push((now - asked).as_secs_f64() * 1000.0);
        last_ready = now;
        n += 1;
        next = (next + 1) % targets.len();
    }
    session.destroy();
    source.destroy();
    drop(targets);
    if let Some(path) = save {
        std::fs::write(path, &stream)?;
        info!(
            "wrote {} bytes of H.264 to {}",
            stream.len(),
            path.display()
        );
    }
    let _ = queue.roundtrip(&mut st);
    let pct = |v: &mut Vec<f64>, p: f64| {
        v.sort_by(f64::total_cmp);
        v.get(((v.len() as f64 * p) as usize).min(v.len().saturating_sub(1)))
            .copied()
            .unwrap_or(0.0)
    };
    if n > 1 {
        info!(
            "{n} dmabuf frames in {:.1}s: interval p50 {:.1} ms, p95 {:.1} ms, min {:.1} ms | request->ready p50 {:.1} ms",
            start.elapsed().as_secs_f64(),
            pct(&mut intervals_ms, 0.5),
            pct(&mut intervals_ms, 0.95),
            pct(&mut intervals_ms, 0.0),
            pct(&mut copy_ms, 0.5),
        );
        if !work_ms.is_empty() {
            info!(
                "GPU convert+encode p50 {:.1} ms, p95 {:.1} ms; {:.1} Mbit/s",
                pct(&mut work_ms, 0.5),
                pct(&mut work_ms, 0.95),
                bytes as f64 * 8.0 / start.elapsed().as_secs_f64() / 1e6
            );
        }
    }
    Ok(n)
}

impl Dispatch<wl_registry::WlRegistry, ()> for State {
    fn event(
        state: &mut Self,
        registry: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_registry::Event::Global {
            name,
            interface,
            version,
        } = event
        {
            match interface.as_str() {
                "wl_output" if version >= 4 => {
                    let o: wl_output::WlOutput = registry.bind(name, 4, qh, name);
                    state.outputs.insert(name, (o, String::new()));
                }
                "ext_output_image_capture_source_manager_v1" => {
                    state.source_mgr = Some(registry.bind(name, 1, qh, ()))
                }
                "ext_image_copy_capture_manager_v1" => {
                    state.capture_mgr = Some(registry.bind(name, 1, qh, ()))
                }
                "zwp_linux_dmabuf_v1" if version >= 3 => {
                    state.dmabuf = Some(registry.bind(name, 3, qh, ()))
                }
                _ => {}
            }
        }
    }
}

impl Dispatch<wl_output::WlOutput, u32> for State {
    fn event(
        state: &mut Self,
        _: &wl_output::WlOutput,
        event: wl_output::Event,
        global: &u32,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_output::Event::Name { name } = event {
            if let Some(o) = state.outputs.get_mut(global) {
                o.1 = name;
            }
        }
    }
}

impl Dispatch<ext_image_copy_capture_session_v1::ExtImageCopyCaptureSessionV1, ()> for State {
    fn event(
        state: &mut Self,
        _: &ext_image_copy_capture_session_v1::ExtImageCopyCaptureSessionV1,
        event: ext_image_copy_capture_session_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        use ext_image_copy_capture_session_v1::Event;
        match event {
            Event::BufferSize { width, height } => {
                state.session.width = width;
                state.session.height = height;
            }
            Event::DmabufDevice { device } => {
                state.session.dmabuf_device = device
                    .get(..8)
                    .map(|b| u64::from_ne_bytes(b.try_into().expect("8 bytes")));
            }
            Event::DmabufFormat { format, modifiers } => {
                let mods = modifiers
                    .chunks_exact(8)
                    .map(|b| u64::from_ne_bytes(b.try_into().expect("8 bytes")))
                    .collect();
                state.session.dmabuf_formats.insert(format, mods);
            }
            Event::Done => state.session.done = true,
            Event::Stopped => state.session.stopped = true,
            _ => {}
        }
    }
}

impl Dispatch<ext_image_copy_capture_frame_v1::ExtImageCopyCaptureFrameV1, ()> for State {
    fn event(
        state: &mut Self,
        _: &ext_image_copy_capture_frame_v1::ExtImageCopyCaptureFrameV1,
        event: ext_image_copy_capture_frame_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        use ext_image_copy_capture_frame_v1::Event;
        match event {
            Event::Ready => state.ready = true,
            Event::Failed { reason } => state.failed = Some(reason),
            _ => {}
        }
    }
}

macro_rules! noop_dispatch {
    ($($t:ty),*) => {$(
        impl Dispatch<$t, ()> for State {
            fn event(_: &mut Self, _: &$t, _: <$t as wayland_client::Proxy>::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {}
        }
    )*};
}
noop_dispatch!(
    wl_buffer::WlBuffer,
    ext_output_image_capture_source_manager_v1::ExtOutputImageCaptureSourceManagerV1,
    ext_image_capture_source_v1::ExtImageCaptureSourceV1,
    ext_image_copy_capture_manager_v1::ExtImageCopyCaptureManagerV1,
    zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1,
    zwp_linux_buffer_params_v1::ZwpLinuxBufferParamsV1
);
