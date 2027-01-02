//! Native model-byte ownership and pickle-free zero-copy model/datacube codecs.
#![deny(unsafe_op_in_unsafe_fn)]

pub mod gguf_writer;
pub mod lease;
pub mod onnx_subset;
pub mod safetensors;
pub mod snapshot;
pub mod spinquant_fold;
pub mod zarr_v3;
