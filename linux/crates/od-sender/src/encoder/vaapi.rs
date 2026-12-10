//! VA-API surfaces for the FFmpeg encoder (`h264_vaapi`): a device on a DRM
//! render node and a pool of NV12 surfaces the encoder is opened with.
//! Frames are converted to NV12 on the CPU as for the other backends
//! ([`super::convert`]) and uploaded into a surface; the encode itself runs
//! on the GPU's video engine (AMD VCN, Intel Quick Sync).
//!
//! ffmpeg-next has no wrapper for hardware contexts, so this is raw FFI,
//! kept in this one module.

use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::ptr;

use anyhow::{Result, anyhow, bail};
use ff::ffi;
use ffmpeg_next as ff;

/// Input surfaces in the pool: one being uploaded, the one being encoded,
/// and slack. Reference pictures live in the encoder's own pool.
const POOL_SURFACES: i32 = 8;

/// DRM render nodes, in order (`/dev/dri/renderD128` first).
pub fn render_nodes() -> Vec<PathBuf> {
    let mut nodes: Vec<PathBuf> = std::fs::read_dir("/dev/dri")
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("renderD"))
        })
        .collect();
    nodes.sort();
    nodes
}

/// A VA-API device and a pool of surfaces of one size, uploaded to from
/// `sw_format` frames.
pub struct HwFrames {
    device: *mut ffi::AVBufferRef,
    frames: *mut ffi::AVBufferRef,
}

// SAFETY: the buffers are reference-counted by FFmpeg (atomically) and only
// used from the thread that owns the encoder at a time; nothing here is
// tied to the thread that created it.
unsafe impl Send for HwFrames {}
// SAFETY: shared use is the capture thread taking surfaces while the encode
// thread reads the pool's pointer: taking a surface goes through FFmpeg's
// thread-safe buffer pool, and nothing mutates the pool after init.
unsafe impl Sync for HwFrames {}

fn check(ret: i32, what: &str) -> Result<()> {
    if ret < 0 {
        bail!("{what}: {}", ff::Error::from(ret));
    }
    Ok(())
}

impl HwFrames {
    pub fn new(node: &Path, width: u32, height: u32, sw_format: ff::format::Pixel) -> Result<Self> {
        let path = CString::new(node.as_os_str().as_encoded_bytes())
            .map_err(|_| anyhow!("bad device path {}", node.display()))?;
        let mut device = ptr::null_mut();
        // SAFETY: out-pointer and a valid C string; on failure `device` stays null.
        check(
            unsafe {
                ffi::av_hwdevice_ctx_create(
                    &mut device,
                    ffi::AVHWDeviceType::AV_HWDEVICE_TYPE_VAAPI,
                    path.as_ptr(),
                    ptr::null_mut(),
                    0,
                )
            },
            &format!("opening VA-API on {}", node.display()),
        )?;
        let mut me = Self {
            device,
            frames: ptr::null_mut(),
        };
        // SAFETY: `device` is a valid device reference.
        me.frames = unsafe { ffi::av_hwframe_ctx_alloc(me.device) };
        if me.frames.is_null() {
            bail!("av_hwframe_ctx_alloc failed");
        }
        // SAFETY: `frames` was just allocated and is not initialized yet; its
        // data is an AVHWFramesContext.
        unsafe {
            let ctx = (*me.frames).data as *mut ffi::AVHWFramesContext;
            (*ctx).format = ffi::AVPixelFormat::AV_PIX_FMT_VAAPI;
            (*ctx).sw_format = sw_format.into();
            (*ctx).width = width as i32;
            (*ctx).height = height as i32;
            (*ctx).initial_pool_size = POOL_SURFACES;
        }
        // SAFETY: as above.
        check(
            unsafe { ffi::av_hwframe_ctx_init(me.frames) },
            &format!("allocating {width}x{height} VA-API surfaces"),
        )?;
        Ok(me)
    }

    /// Take over `frames`, a reference to an initialized VA-API surface pool
    /// made elsewhere (a filter's output); keeps its device alive too.
    #[cfg(feature = "zerocopy")]
    pub fn from_frames_ref(frames: *mut ffi::AVBufferRef) -> Result<Self> {
        if frames.is_null() {
            bail!("no VA-API surface pool");
        }
        // SAFETY: `frames` is a valid reference whose data is an
        // AVHWFramesContext; its device_ref outlives it, and we take our own.
        let device = unsafe {
            let ctx = (*frames).data as *const ffi::AVHWFramesContext;
            ffi::av_buffer_ref((*ctx).device_ref)
        };
        Ok(Self { device, frames })
    }

    /// The surfaces' size.
    pub fn size(&self) -> (u32, u32) {
        // SAFETY: `frames` is a valid, initialized frames context.
        unsafe {
            let ctx = (*self.frames).data as *const ffi::AVHWFramesContext;
            ((*ctx).width as u32, (*ctx).height as u32)
        }
    }

    /// The pool itself, borrowed, for APIs that take their own reference.
    #[cfg(feature = "zerocopy")]
    pub fn frames_ptr(&self) -> *mut ffi::AVBufferRef {
        self.frames
    }

    /// A new reference to the surface pool, for `AVCodecContext.hw_frames_ctx`
    /// (the codec context takes ownership of it).
    pub fn new_ref(&self) -> Result<*mut ffi::AVBufferRef> {
        // SAFETY: `frames` is a valid, initialized reference.
        let r = unsafe { ffi::av_buffer_ref(self.frames) };
        if r.is_null() {
            bail!("av_buffer_ref failed");
        }
        Ok(r)
    }

    /// A free surface from the pool; it returns to the pool when dropped.
    pub fn surface(&self) -> Result<ff::frame::Video> {
        let mut hw = ff::frame::Video::empty();
        // SAFETY: `hw` is an empty frame we own; `frames` is initialized.
        check(
            unsafe { ffi::av_hwframe_get_buffer(self.frames, hw.as_mut_ptr(), 0) },
            "no free VA-API surface",
        )?;
        Ok(hw)
    }

    /// Copy a CPU frame into a free surface; the result carries the source
    /// frame's properties (colour description).
    pub fn upload(&self, sw: &ff::frame::Video) -> Result<ff::frame::Video> {
        let mut hw = ff::frame::Video::empty();
        // SAFETY: `hw` is an empty frame we own, `sw` a valid frame of the
        // pool's sw_format and size.
        unsafe {
            check(
                ffi::av_hwframe_get_buffer(self.frames, hw.as_mut_ptr(), 0),
                "no free VA-API surface",
            )?;
            check(
                ffi::av_hwframe_transfer_data(hw.as_mut_ptr(), sw.as_ptr(), 0),
                "uploading to a VA-API surface",
            )?;
            check(
                ffi::av_frame_copy_props(hw.as_mut_ptr(), sw.as_ptr()),
                "av_frame_copy_props",
            )?;
        }
        Ok(hw)
    }
}

impl Drop for HwFrames {
    fn drop(&mut self) {
        // SAFETY: both are null or references we own; av_buffer_unref nulls them.
        unsafe {
            ffi::av_buffer_unref(&mut self.frames);
            ffi::av_buffer_unref(&mut self.device);
        }
    }
}

/// A VA-API surface exported as a dmabuf (DRM PRIME) the compositor can
/// write into. The dmabuf fds stay open as long as this lives.
pub struct ExportedSurface {
    surface: ff::frame::Video,
    drm: ff::frame::Video,
}

// SAFETY: as for HwFrames; the frames are reference-counted FFmpeg objects.
unsafe impl Send for ExportedSurface {}

impl ExportedSurface {
    pub fn new(surface: ff::frame::Video) -> Result<Self> {
        let mut drm = ff::frame::Video::empty();
        // SAFETY: `drm` is an empty frame we own; mapping fills it with an
        // AVDRMFrameDescriptor in data[0] that references `surface`.
        unsafe {
            (*drm.as_mut_ptr()).format = ffi::AVPixelFormat::AV_PIX_FMT_DRM_PRIME as i32;
            check(
                ffi::av_hwframe_map(
                    drm.as_mut_ptr(),
                    surface.as_ptr(),
                    (ffi::AV_HWFRAME_MAP_READ as i32) | (ffi::AV_HWFRAME_MAP_WRITE as i32),
                ),
                "exporting a VA-API surface as a dmabuf",
            )?;
        }
        Ok(Self { surface, drm })
    }

    /// The surface, for the encoder.
    pub fn surface(&self) -> &ff::frame::Video {
        &self.surface
    }

    /// Objects (fds, modifiers) and layers (DRM fourcc, planes).
    pub fn descriptor(&self) -> &ffi::AVDRMFrameDescriptor {
        // SAFETY: a DRM PRIME frame's data[0] is its descriptor, alive as
        // long as the frame.
        unsafe { &*((*self.drm.as_ptr()).data[0] as *const ffi::AVDRMFrameDescriptor) }
    }
}

/// A frame the compositor wrote into a VA-API surface (zero-copy capture),
/// lent to the encoder. Capture does not reuse the surface until this drops.
// Read only by the zero-copy encoder (zerocopy builds); without it nothing
// asks for dmabuf capture.
#[cfg_attr(not(feature = "zerocopy"), allow(dead_code))]
pub struct GpuFrame {
    surface: ff::frame::Video,
    pool: std::sync::Arc<HwFrames>,
    busy: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

// SAFETY: as for ExportedSurface.
unsafe impl Send for GpuFrame {}

#[cfg_attr(not(feature = "zerocopy"), allow(dead_code))]
impl GpuFrame {
    /// Lend `surface` (of `pool`); `busy` is set until the frame drops.
    pub fn lend(
        surface: &ff::frame::Video,
        pool: std::sync::Arc<HwFrames>,
        busy: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) -> Result<Self> {
        let mut r = ff::frame::Video::empty();
        // SAFETY: a new reference to a valid frame's buffers.
        check(
            unsafe { ffi::av_frame_ref(r.as_mut_ptr(), surface.as_ptr()) },
            "av_frame_ref",
        )?;
        busy.store(true, std::sync::atomic::Ordering::Release);
        Ok(Self {
            surface: r,
            pool,
            busy,
        })
    }

    pub fn surface(&self) -> &ff::frame::Video {
        &self.surface
    }

    /// The pool the surface belongs to (BGRX, the capture size).
    pub fn pool(&self) -> &std::sync::Arc<HwFrames> {
        &self.pool
    }
}

impl Drop for GpuFrame {
    fn drop(&mut self) {
        self.busy.store(false, std::sync::atomic::Ordering::Release);
    }
}
