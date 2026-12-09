use tracing_subscriber::EnvFilter;

pub(crate) fn init() {
    let rust_log = std::env::var("RUST_LOG").ok();
    tracing_subscriber::fmt()
        .with_env_filter(filter(rust_log.as_deref()))
        .init();
}

fn filter(rust_log: Option<&str>) -> EnvFilter {
    // A user-supplied global directive must override the default. Adding the
    // default afterward would replace RUST_LOG=warn, off, or debug with info.
    EnvFilter::new(format!("info,{}", rust_log.unwrap_or_default()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{self, Write};
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Default)]
    struct Output(Arc<Mutex<Vec<u8>>>);

    impl Write for Output {
        fn write(&mut self, data: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(data);
            Ok(data.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn messages(directives: Option<&str>) -> Vec<String> {
        let output = Output::default();
        let writer = output.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_env_filter(filter(directives))
            .with_writer(move || writer.clone())
            .without_time()
            .with_ansi(false)
            .with_target(false)
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            tracing::trace!(target: "log_test_dependency", "dep_trace");
            tracing::debug!(target: "log_test_dependency", "dep_debug");
            tracing::info!(target: "log_test_dependency", "dep_info");
            tracing::warn!(target: "log_test_dependency", "dep_warn");
            tracing::error!(target: "log_test_dependency", "dep_error");
            tracing::trace!(target: "log_test_server", "server_trace");
            tracing::debug!(target: "log_test_server", "server_debug");
            tracing::info!(target: "log_test_server", "server_info");
            tracing::warn!(target: "log_test_server", "server_warn");
            tracing::error!(target: "log_test_server", "server_error");
        });
        let bytes = output.0.lock().unwrap().clone();
        String::from_utf8(bytes)
            .unwrap()
            .lines()
            .map(|line| line.split_whitespace().last().unwrap().to_owned())
            .collect()
    }

    fn assert_messages(directives: Option<&str>, expected: &[&str]) {
        assert_eq!(
            messages(directives),
            expected
                .iter()
                .map(|value| value.to_string())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn absent_or_empty_configuration_keeps_info_default() {
        for value in [None, Some("")] {
            assert_messages(
                value,
                &[
                    "dep_info",
                    "dep_warn",
                    "dep_error",
                    "server_info",
                    "server_warn",
                    "server_error",
                ],
            );
        }
    }

    #[test]
    fn global_warn_suppresses_info() {
        assert_messages(
            Some("warn"),
            &["dep_warn", "dep_error", "server_warn", "server_error"],
        );
    }

    #[test]
    fn global_off_suppresses_all_events() {
        assert_messages(Some("off"), &[]);
    }

    #[test]
    fn global_debug_enables_debug_events() {
        assert_messages(
            Some("debug"),
            &[
                "dep_debug",
                "dep_info",
                "dep_warn",
                "dep_error",
                "server_debug",
                "server_info",
                "server_warn",
                "server_error",
            ],
        );
    }

    #[test]
    fn target_directive_keeps_info_default_elsewhere() {
        assert_messages(
            Some("log_test_dependency=debug"),
            &[
                "dep_debug",
                "dep_info",
                "dep_warn",
                "dep_error",
                "server_info",
                "server_warn",
                "server_error",
            ],
        );
    }

    #[test]
    fn target_directive_overrides_explicit_global_level() {
        assert_messages(
            Some("warn,log_test_dependency=debug"),
            &[
                "dep_debug",
                "dep_info",
                "dep_warn",
                "dep_error",
                "server_warn",
                "server_error",
            ],
        );
    }
}
