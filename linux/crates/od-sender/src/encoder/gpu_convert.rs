//! GPU colour conversion for VA-API zero-copy: BGRX surfaces (what capture
//! writes into, full-range RGB) to NV12 surfaces with BT.709 limited-range
//! coefficients (what the stream's VUI announces), through FFmpeg's
//! `scale_vaapi` on the GPU's video processor. Needs the `zerocopy` feature
//! (libavfilter).

use anyhow::{Context as _, Result, anyhow, bail};
use ff::ffi;
use ffmpeg_next as ff;

use super::vaapi::HwFrames;

pub struct GpuConvert {
    graph: ff::filter::Graph,
}

// SAFETY: the graph is only used by the thread that owns this at a time.
unsafe impl Send for GpuConvert {}

fn check(ret: i32, what: &str) -> Result<()> {
    if ret < 0 {
        bail!("{what}: {}", ff::Error::from(ret));
    }
    Ok(())
}

impl GpuConvert {
    /// Convert surfaces of `input` (BGRX) to `out_width`x`out_height` NV12
    /// (the encoder's even size; the same as the input but for an odd edge).
    pub fn new(input: &HwFrames, out_width: u32, out_height: u32) -> Result<Self> {
        let (width, height) = input.size();
        // NV12, BT.709 matrix, limited range: what the stream's VUI announces.
        let convert = format!(
            "scale_vaapi=w={out_width}:h={out_height}:format=nv12:out_color_matrix=bt709:out_range=tv"
        );
        let mut graph = ff::filter::Graph::new();
        let buffer = ff::filter::find("buffer").context("libavfilter has no buffer source")?;
        let sink = ff::filter::find("buffersink").context("libavfilter has no buffer sink")?;
        // SAFETY: the source is allocated in our graph, given its parameters
        // (the pool gets its own reference; the struct is freed here) and
        // only then initialized: a GPU pixel format needs the pool at init.
        unsafe {
            let name = std::ffi::CString::new("in").expect("no NUL");
            let ctx = ffi::avfilter_graph_alloc_filter(
                graph.as_mut_ptr(),
                buffer.as_ptr(),
                name.as_ptr(),
            );
            if ctx.is_null() {
                bail!("avfilter_graph_alloc_filter failed");
            }
            let par = ffi::av_buffersrc_parameters_alloc();
            if par.is_null() {
                bail!("av_buffersrc_parameters_alloc failed");
            }
            (*par).format = ffi::AVPixelFormat::AV_PIX_FMT_VAAPI as i32;
            (*par).width = width as i32;
            (*par).height = height as i32;
            (*par).time_base = ffi::AVRational {
                num: 1,
                den: 1_000_000,
            };
            (*par).sample_aspect_ratio = ffi::AVRational { num: 1, den: 1 };
            (*par).hw_frames_ctx = input.frames_ptr();
            (*par).color_space = ffi::AVColorSpace::AVCOL_SPC_RGB;
            (*par).color_range = ffi::AVColorRange::AVCOL_RANGE_JPEG;
            let r = ffi::av_buffersrc_parameters_set(ctx, par);
            ffi::av_free(par.cast());
            check(r, "buffer source parameters")?;
            check(
                ffi::avfilter_init_str(ctx, std::ptr::null()),
                "buffer source",
            )?;
        }
        graph.add(&sink, "out", "").context("buffer sink")?;
        graph
            .output("in", 0)?
            .input("out", 0)?
            .parse(&convert)
            .with_context(|| format!("{convert} (is scale_vaapi in this FFmpeg?)"))?;
        graph
            .validate()
            .context("configuring the GPU colour conversion")?;
        Ok(Self { graph })
    }

    /// The NV12 surface pool the conversion writes into, for the encoder.
    pub fn output_frames(&mut self) -> Result<HwFrames> {
        let mut out = self.graph.get("out").context("no sink")?;
        // SAFETY: a configured buffersink; we take our own reference.
        let frames = unsafe {
            let ctx = ffi::av_buffersink_get_hw_frames_ctx(out.as_mut_ptr());
            if ctx.is_null() {
                bail!("the GPU colour conversion has no output surface pool");
            }
            ffi::av_buffer_ref(ctx)
        };
        HwFrames::from_frames_ref(frames)
    }

    /// Convert one BGRX surface; the result is an NV12 surface of
    /// [`Self::output_frames`].
    pub fn convert(&mut self, surface: &ff::frame::Video) -> Result<ff::frame::Video> {
        let mut input = ff::frame::Video::empty();
        // SAFETY: `surface` is a valid frame; the reference shares its
        // buffers, and the colour fields are set on our copy only.
        unsafe {
            check(
                ffi::av_frame_ref(input.as_mut_ptr(), surface.as_ptr()),
                "av_frame_ref",
            )?;
            (*input.as_mut_ptr()).colorspace = ffi::AVColorSpace::AVCOL_SPC_RGB;
            (*input.as_mut_ptr()).color_range = ffi::AVColorRange::AVCOL_RANGE_JPEG;
        }
        self.graph
            .get("in")
            .context("no source")?
            .source()
            .add(&input)
            .map_err(|e| anyhow!("GPU colour conversion input: {e}"))?;
        let mut out = ff::frame::Video::empty();
        self.graph
            .get("out")
            .context("no sink")?
            .sink()
            .frame(&mut out)
            .map_err(|e| anyhow!("GPU colour conversion output: {e}"))?;
        Ok(out)
    }
}
