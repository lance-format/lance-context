use super::*;

#[test]
fn concurrent_writers_share_one_limit_without_integer_wraparound() {
    let budget = StorageBudget::new(100);
    let accepted = std::thread::scope(|scope| {
        let writers: Vec<_> = (0..16).map(|_| scope.spawn(|| budget.debit(7))).collect();
        writers
            .into_iter()
            .filter_map(|writer| writer.join().unwrap().ok())
            .count()
    });
    assert_eq!(accepted, 14);
    assert_eq!(budget.charged(), 98);
    assert!(budget.denied());

    let maximum = StorageBudget::new(u64::MAX);
    maximum.debit(u64::MAX - 1).unwrap();
    assert_eq!(
        maximum.debit(2).unwrap_err().code,
        ErrorCode::ResourcesExhausted
    );
    assert_eq!(maximum.charged(), u64::MAX - 1);
    assert_eq!(
        maximum.debit(1).unwrap_err().code,
        ErrorCode::ResourcesExhausted,
        "a refusal terminates the budget even when a smaller write would fit"
    );
    assert_eq!(maximum.charged(), u64::MAX - 1);
    assert_eq!(
        StorageBudget::new(u64::MAX).debit(u64::MAX).unwrap(),
        u64::MAX
    );
}

#[test]
fn result_handoff_and_refused_writes_have_one_terminal_order() {
    let registry = Arc::new(StorageBudgets::default());
    for _ in 0..32 {
        let registration = registry.register("query", 8).unwrap();
        let request = StorageDebit {
            query: "query".into(),
            token: registration.token.to_string(),
            bytes: 9,
        };
        let barrier = std::sync::Barrier::new(3);
        let (finished, charged) = std::thread::scope(|scope| {
            let finish = scope.spawn(|| {
                barrier.wait();
                registration.finish()
            });
            let debit = scope.spawn(|| {
                barrier.wait();
                registry.debit(request.clone())
            });
            barrier.wait();
            (finish.join().unwrap(), debit.join().unwrap())
        });
        match charged.unwrap_err().code() {
            tonic::Code::ResourceExhausted => {
                assert_eq!(finished.unwrap_err().code, ErrorCode::ResourcesExhausted);
            }
            tonic::Code::FailedPrecondition => finished.unwrap(),
            code => panic!("unexpected debit result: {code:?}"),
        }
        assert_eq!(
            registry
                .debit(StorageDebit {
                    bytes: 0,
                    ..request
                })
                .unwrap_err()
                .code(),
            tonic::Code::FailedPrecondition,
        );
        let next = registry.register("query", 8).unwrap();
        drop(registration);
        registry
            .debit(StorageDebit {
                query: "query".into(),
                token: next.token.to_string(),
                bytes: 8,
            })
            .unwrap();
        drop(next);
        assert!(registry.entries.lock().unwrap().is_empty());
    }
}

#[tokio::test]
async fn ending_a_query_rejects_late_writes_and_fences_reused_query_names() {
    let registry = Arc::new(StorageBudgets::default());
    let first = registry.register("query", 20).unwrap();
    let reference = first.reference(Url::parse("http://127.0.0.1:1234").unwrap());
    let writer = OutputCharge::Local {
        registry: Arc::clone(&registry),
        reference,
    };
    writer.debit(10).await.unwrap();
    assert!(registry.register("query", 20).is_err());
    let original = Arc::clone(first.budget());
    drop(first);
    let second = registry.register("query", 20).unwrap();
    let error = writer.debit(5).await.unwrap_err();
    assert_eq!(
        QueryError::from_datafusion(&error).code,
        ErrorCode::IntermediateUnavailable
    );
    assert!(
        writer.debit(0).await.is_err(),
        "late empty writes also need a live token"
    );
    assert_eq!(original.charged(), 10);
    assert_eq!(second.budget().charged(), 0);
    drop(second);
    assert!(registry.entries.lock().unwrap().is_empty());
}

/// Attempts of a stage cache entry a query builds write under the entry's
/// name and charge the query's budget, until the query ends; the name cannot
/// be taken by another query meanwhile.
#[tokio::test]
async fn aliases_charge_their_query_until_it_ends() {
    let registry = Arc::new(StorageBudgets::default());
    let owner = Url::parse("http://127.0.0.1:1234").unwrap();
    let registration = registry.register("query", 20).unwrap();
    registration.alias("entry").unwrap();
    registration.alias("entry").unwrap();
    let writer = OutputCharge::Local {
        registry: Arc::clone(&registry),
        reference: registration.reference_for(owner.clone(), "entry"),
    };
    writer.debit(10).await.unwrap();
    assert_eq!(registration.budget().charged(), 10);
    let other = registry.register("other", 20).unwrap();
    assert_eq!(
        other.alias("entry").unwrap_err().code,
        ErrorCode::Internal,
        "an entry is built by one query"
    );
    assert!(registry.register("entry", 20).is_err());

    registration.finish().unwrap();
    assert!(
        writer.debit(1).await.is_err(),
        "the alias ends with its query"
    );
    assert_eq!(registration.budget().charged(), 10);
    other.alias("entry").unwrap();
    drop((registration, other));
    assert!(registry.entries.lock().unwrap().is_empty());
}
