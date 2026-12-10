//! Capture of one Wayland output through `ext-image-copy-capture-v1` into
//! VA-API surfaces exported as dmabufs: the compositor copies each frame on
//! the GPU straight into a surface the encoder can take, with no readback
//! to the CPU. The zero-copy VA-API encoder converts and encodes them on
//! the GPU too ([`crate::encoder::gpu_convert`]).

use std::collections::HashMap;
use std::os::fd::BorrowedFd;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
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
use crate::encoder::vaapi::{ExportedSurface, GpuFrame, HwFrames, render_nodes};

/// Surfaces the compositor writes into, in turn.
const SURFACES: usize = 4;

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
    /// Lent to the encoder ([`GpuFrame`]): not written again until returned.
    busy: Arc<AtomicBool>,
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
    Ok(Target {
        surface,
        buffer,
        busy: Arc::default(),
    })
}

/// A captured frame: the surface the compositor wrote into, lent until it
/// drops.
pub struct DmabufFrame {
    pub width: u32,
    pub height: u32,
    pub frame: GpuFrame,
    /// When the compositor said the frame was ready.
    pub ready_at: Instant,
}

/// Why dmabuf capture could not start; the caller captures into shm instead.
#[derive(Debug)]
pub struct Unsupported(pub String);

impl std::fmt::Display for Unsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Unsupported {}

/// Allocate the surfaces for the session's current size.
fn allocate(
    st: &State,
    dmabuf: &zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1,
    qh: &QueueHandle<State>,
    node: &Path,
) -> Result<(Arc<HwFrames>, Vec<Target>)> {
    let (width, height) = (st.session.width, st.session.height);
    let bgrx = ff::format::Pixel::from(ff::ffi::AVPixelFormat::AV_PIX_FMT_BGR0);
    let frames = Arc::new(HwFrames::new(node, width, height, bgrx)?);
    let mut targets = Vec::with_capacity(SURFACES);
    for _ in 0..SURFACES {
        let surface = ExportedSurface::new(frames.surface()?)?;
        targets.push(wrap(
            dmabuf,
            qh,
            surface,
            width,
            height,
            &st.session.dmabuf_formats,
        )?);
    }
    Ok((frames, targets))
}

/// Capture `output_name` into VA-API surfaces until `stop` is set, the
/// compositor stops the session, or `duration` passes. Errs with
/// [`Unsupported`] before the first frame when the compositor or the GPU
/// cannot capture this way.
pub fn capture_dmabuf(
    output_name: &str,
    include_cursor: bool,
    duration: Duration,
    stop: Arc<AtomicBool>,
    mut on_frame: impl FnMut(DmabufFrame),
) -> Result<u64> {
    let unsupported = |why: String| anyhow::Error::new(Unsupported(why));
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
        .ok_or_else(|| unsupported("no ext_output_image_capture_source_manager_v1".into()))?;
    let capture_mgr = st
        .capture_mgr
        .clone()
        .ok_or_else(|| unsupported("no ext_image_copy_capture_manager_v1".into()))?;
    let dmabuf = st
        .dmabuf
        .clone()
        .ok_or_else(|| unsupported("compositor lacks zwp_linux_dmabuf_v1 v3+".into()))?;
    let output = st
        .outputs
        .values()
        .find(|(_, n)| n == output_name)
        .map(|(o, _)| o.clone())
        .with_context(|| format!("no output {output_name}"))?;
    let node = render_nodes()
        .into_iter()
        .next()
        .ok_or_else(|| unsupported("no DRM render node".into()))?;

    let source = source_mgr.create_source(&output, &qh, ());
    let options = if include_cursor {
        ext_image_copy_capture_manager_v1::Options::PaintCursors
    } else {
        ext_image_copy_capture_manager_v1::Options::empty()
    };
    let session = capture_mgr.create_session(&source, options, &qh, ());
    let deadline = Instant::now() + Duration::from_secs(5);
    while !st.session.done {
        if stop.load(Ordering::Relaxed) {
            return Ok(0);
        }
        if Instant::now() >= deadline {
            bail!("the compositor did not describe the capture session within 5 s");
        }
        dispatch_with_timeout(&conn, &mut queue, &mut st, Duration::from_millis(100))?;
    }
    if st.session.dmabuf_formats.is_empty() {
        return Err(unsupported(
            "the compositor offers no dmabuf capture".into(),
        ));
    }
    info!(
        "zero-copy capture: {}x{} into VA-API surfaces on {}",
        st.session.width,
        st.session.height,
        node.display()
    );
    let (mut frames, mut targets) =
        allocate(&st, &dmabuf, &qh, &node).map_err(|e| unsupported(format!("{e:#}")))?;
    queue.roundtrip(&mut st)?;

    let start = Instant::now();
    let mut next = 0;
    let mut n = 0u64;
    while start.elapsed() < duration && !st.session.stopped && !stop.load(Ordering::Relaxed) {
        let (w, h) = (st.session.width, st.session.height);
        // Resized: new surfaces; frames still lent keep theirs alive.
        if frames.size() != (w, h) {
            (frames, targets) = allocate(&st, &dmabuf, &qh, &node)?;
            next = 0;
        }
        // The next surface the encoder is not holding.
        let Some(i) = (0..targets.len())
            .map(|k| (next + k) % targets.len())
            .find(|&k| !targets[k].busy.load(Ordering::Acquire))
        else {
            dispatch_with_timeout(&conn, &mut queue, &mut st, Duration::from_millis(2))?;
            continue;
        };
        let t = &targets[i];
        let frame = session.create_frame(&qh, ());
        frame.attach_buffer(&t.buffer);
        frame.damage_buffer(0, 0, w as i32, h as i32);
        frame.capture();
        st.ready = false;
        st.failed = None;
        while !st.ready && st.failed.is_none() && !st.session.stopped {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            dispatch_with_timeout(&conn, &mut queue, &mut st, Duration::from_millis(250))?;
        }
        frame.destroy();
        if let Some(reason) = st.failed.take() {
            use ext_image_copy_capture_frame_v1::FailureReason;
            match reason {
                WEnum::Value(FailureReason::BufferConstraints) if n == 0 => {
                    return Err(unsupported(
                        "the compositor rejected the VA-API surfaces".into(),
                    ));
                }
                // Resized under the frame: the top of the loop reallocates.
                WEnum::Value(FailureReason::BufferConstraints) => continue,
                WEnum::Value(FailureReason::Stopped) => break,
                other => {
                    warn!("frame failed: {other:?}");
                    continue;
                }
            }
        }
        if !st.ready {
            break;
        }
        let now = Instant::now();
        on_frame(DmabufFrame {
            width: w,
            height: h,
            frame: GpuFrame::lend(t.surface.surface(), frames.clone(), t.busy.clone())?,
            ready_at: now,
        });
        n += 1;
        next = (i + 1) % targets.len();
    }
    session.destroy();
    source.destroy();
    drop(targets);
    let _ = queue.roundtrip(&mut st);
    Ok(n)
}

/// `od-sender dev capture-test --dmabuf`: capture `output_name` for
/// `duration` and report the timing; with `encode`, also convert and encode
/// each frame on the GPU (`zerocopy` builds), writing the stream to `save`.
pub fn capture_test(
    output_name: &str,
    duration: Duration,
    encode: bool,
    save: Option<&Path>,
) -> Result<u64> {
    #[cfg(not(feature = "zerocopy"))]
    if encode {
        bail!("--encode needs a build with the zerocopy feature");
    }
    #[cfg(feature = "zerocopy")]
    let mut pipeline: Option<crate::encoder::Encoder> = None;
    let mut intervals_ms = Vec::new();
    // Filled by the encode step, which only zerocopy builds have.
    #[cfg_attr(not(feature = "zerocopy"), allow(unused_mut))]
    let mut work_ms: Vec<f64> = Vec::new();
    #[cfg_attr(not(feature = "zerocopy"), allow(unused_mut))]
    let mut bytes = 0usize;
    #[cfg_attr(not(feature = "zerocopy"), allow(unused_mut))]
    let mut stream: Vec<u8> = Vec::new();
    let mut last: Option<Instant> = None;
    let start = Instant::now();
    let stop = Arc::new(AtomicBool::new(false));
    #[cfg_attr(not(feature = "zerocopy"), allow(unused_mut))]
    let mut failure: Option<anyhow::Error> = None;
    let n = capture_dmabuf(output_name, false, duration, stop.clone(), |f| {
        if let Some(prev) = last {
            intervals_ms.push((f.ready_at - prev).as_secs_f64() * 1000.0);
        }
        last = Some(f.ready_at);
        #[cfg(feature = "zerocopy")]
        if encode && failure.is_none() {
            let t0 = Instant::now();
            let frame = crate::backend::Frame {
                captured_at: f.ready_at,
                presentation_ns: None,
                buf: crate::backend::FrameBuf::Dmabuf {
                    width: f.width,
                    height: f.height,
                    frame: f.frame,
                },
            };
            let enc = match pipeline.as_mut() {
                Some(e) => e,
                None => match crate::encoder::Encoder::new(
                    f.width,
                    f.height,
                    crate::encoder::EncoderSettings {
                        backend: crate::encoder::Backend::Vaapi,
                        bitrate_bps: 20_000_000,
                        max_fps: 60.0,
                        threads: 1,
                    },
                ) {
                    Ok(e) => pipeline.insert(e),
                    Err(e) => {
                        failure = Some(e);
                        stop.store(true, Ordering::Relaxed);
                        return;
                    }
                },
            };
            match enc.encode(&frame, intervals_ms.is_empty()) {
                Ok(units) => {
                    for u in units {
                        bytes += u.unit.annexb.len();
                        if save.is_some() {
                            stream.extend_from_slice(&u.unit.annexb);
                        }
                    }
                }
                Err(e) => {
                    failure = Some(e);
                    stop.store(true, Ordering::Relaxed);
                }
            }
            work_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
    })?;
    if let Some(e) = failure {
        return Err(e);
    }
    let pct = |v: &mut Vec<f64>, p: f64| {
        v.sort_by(f64::total_cmp);
        v.get(((v.len() as f64 * p) as usize).min(v.len().saturating_sub(1)))
            .copied()
            .unwrap_or(0.0)
    };
    if n > 1 {
        info!(
            "{n} dmabuf frames in {:.1}s: interval p50 {:.1} ms, p95 {:.1} ms, min {:.1} ms",
            start.elapsed().as_secs_f64(),
            pct(&mut intervals_ms, 0.5),
            pct(&mut intervals_ms, 0.95),
            pct(&mut intervals_ms, 0.0),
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
    if let Some(path) = save {
        std::fs::write(path, &stream)?;
        info!(
            "wrote {} bytes of H.264 to {}",
            stream.len(),
            path.display()
        );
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
