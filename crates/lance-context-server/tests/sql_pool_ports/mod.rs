//! Own fixture listeners until startup and never reissue an address in this test process.

use std::collections::BTreeSet;
use std::fmt;
use std::net::TcpListener;
use std::sync::Mutex;

// Restarts deliberately keep their original addresses. A different fixture must
// not choose one while its child is starting or temporarily stopped.
static ISSUED: Mutex<BTreeSet<u16>> = Mutex::new(BTreeSet::new());

pub(super) struct ReservedPort {
    port: u16,
    listener: Mutex<Option<TcpListener>>,
}

impl ReservedPort {
    pub(super) fn new() -> Self {
        let mut issued = ISSUED.lock().unwrap_or_else(|error| error.into_inner());
        for _ in 0..128 {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            if issued.insert(port) {
                return Self {
                    port,
                    listener: Mutex::new(Some(listener)),
                };
            }
        }
        panic!("could not reserve a port not already issued to a SQL pool fixture");
    }

    pub(super) fn release_for_startup(&self) {
        // A restart uses the same reservation after the previous child exits.
        // Unused reservations close naturally when their fixture is dropped.
        self.listener
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .take();
    }
}

impl fmt::Display for ReservedPort {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.port.fmt(formatter)
    }
}
