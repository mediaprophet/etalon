#![cfg_attr(target_arch = "wasm32", no_main)]
#![cfg(not(target_arch = "wasm32"))]
use etalon_benchmark::Benchmark;
use pollster::block_on;

mod bind_groups;
mod computepass;
mod renderpass;
mod resource_creation;
mod shader;

struct DeviceState {
    adapter_info: etalon::AdapterInfo,
    device: etalon::Device,
    queue: etalon::Queue,
}

impl DeviceState {
    fn new() -> Self {
        #[cfg(all(feature = "tracy", not(target_env = "ohos")))]
        tracy_client::Client::start();
        #[cfg(all(feature = "tracy", target_env = "ohos"))]
        eprintln!("Tracy profiling is unsupported by the OpenHarmony public NDK; benchmark timing remains enabled.");

        let base_backend = if cfg!(target_os = "macos") {
            // We don't want to use Molten-VK on Mac.
            etalon::Backends::METAL
        } else {
            etalon::Backends::all()
        };

        let instance = etalon::Instance::new(etalon::InstanceDescriptor {
            backends: etalon::Backends::from_env().unwrap_or(base_backend),
            ..etalon::InstanceDescriptor::new_without_display_handle_from_env()
        });

        let adapter = block_on(etalon::util::initialize_adapter_from_env_or_default(
            &instance, None,
        ))
        .unwrap();

        let adapter_info = adapter.get_info();

        println!(
            "  Using adapter: {} ({:?})",
            adapter_info.name, adapter_info.backend
        );

        let (device, queue) = block_on(adapter.request_device(&etalon::DeviceDescriptor {
            required_features: adapter.features(),
            required_limits: adapter.limits(),
            default_queue: etalon::QueueDescriptor { label: None },
            memory_hints: etalon::MemoryHints::Performance,
            experimental_features: unsafe { etalon::ExperimentalFeatures::enabled() },
            label: None,
            trace: etalon::Trace::Off,
        }))
        .unwrap();

        Self {
            adapter_info,
            device,
            queue,
        }
    }
}

fn main() {
    let benchmarks = vec![
        Benchmark {
            name: "Device::create_bind_group",
            func: bind_groups::run_bench,
        },
        Benchmark {
            name: "Device::create_buffer",
            func: resource_creation::run_bench,
        },
        Benchmark {
            name: "prism::front",
            func: shader::frontends,
        },
        Benchmark {
            name: "prism::valid",
            func: shader::validation,
        },
        Benchmark {
            name: "prism::compact",
            func: shader::compact,
        },
        Benchmark {
            name: "prism::back",
            func: shader::backends,
        },
        Benchmark {
            name: "Renderpass Encoding",
            func: renderpass::run_bench,
        },
        Benchmark {
            name: "Computepass Encoding",
            func: computepass::run_bench,
        },
    ];

    etalon_benchmark::main(benchmarks);
}
