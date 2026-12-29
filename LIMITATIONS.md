# Blood Language Limitations and Workarounds

Facts verified against Blood 0.0.26 (`share/skill/SKILL.md`, compiler probes in
`packages/bloodtorch-probes`). Where the skill and compiler differ, the compiler is authoritative.

| Feature / issue | Observed behavior | Workaround used in BloodTorch |
|---|---|---|
| `std.sync.Shared<T>` is `linear` | Embedding it in a struct makes the struct linear; every Tensor would need explicit consumption | Engine-owned storage arena; Tensors are affine metadata (storage id + offset/shape/strides) |
| Function pointer values cannot carry `fails` rows | Stored closures/functions must have no captures, `needs`, or `fails` | Dispatch kernels take `mut Engine` + `DispatchArgs` and return `Result<Tensor, BtError>` as a value |
| Calling a function-pointer field directly (`e.f(...)`) is rejected | Must extract to a local first | `let run = e.f; run(mut e, args)` |
| Method lookup is namespace-bound | Methods on `Engine` must be declared in namespace `bloodtorch.engine` (same namespace as type's home) | All Engine extension files use `namespace bloodtorch.engine`; other subsystems are free functions |
| No `use`/imports | Code references fully qualified names (`bloodtorch.core.DType`) and packages must list deps | Package manifests list explicit `.Path` deps; namespaces match package names |
| `type` aliases need a `where` rule | `type X = fn(...)` rejected; plain aliases not supported | Use structs/enums or inline function pointer types |
| `let mut` removed | Locals mutable by default | Use `let` only |
| `..old` struct update moves the base | Cannot use after partial update with affine fields | Construct new structs field-by-field, cloning owned fields explicitly |
| No operator overloading | Blood arithmetic, bitwise, logical, and unary operators are non-overloadable built-ins (verified in the Blood skill references `language.md` section "Derives, traits, patterns", lines 380-382; also `traps.md` "Other omissions") | The native Blood API uses explicit methods/functions (`e.add(a,b)`) and C ABI calls; no operator syntax is available |
| No mutable globals / statics | Global state would need linear/unsafe machinery | Engine instance owns all state; FFI uses `std.hot` shared boxes keyed by `u64` handles |
| Recursive enum cells unique-owned, generic constraits (`Discard`/`Portable`/`Storable`) | Linear/foreign types need explicit bounds; closures capturing `mut` borrows cannot be stored | Avoid storing closures; keep Engine state affine; `std.hot` boxes use `Portable + Storable` Engine |
| Closures: stored function pointers cannot capture; brace closure syntax; `\|x\|` legacy | Immediate inline closures work; stored must be non-capturing | Inline closures only in std APIs; no user-stored closures in core |
| `blood lint --fix` leaves `needless_clone` advice | Lint advice reported for `Vec` clones in some generic calls; not auto-fixed | Tracked cleanup backlog; tests still pass; ownership semantics verified manually |
| Workspace `toolchain` is root-only | Member `package.blood` cannot declare `toolchain` | Pin in workspace.blood; member manifests have name/version/deps/ffi only |
| No destructors/`Drop` trait | Affine drops free known fields; linear must be consumed | Arena lifetime; future allocator/refcount design must respect linear rules |
| `??` on a `Result` value returned without a `fails` row | Compiler rejected `??` there; works for calls that can fail or Option | Match on Result explicitly in kernel dispatch glue |
| `f16` float literal syntax rejected | Only `f32`/`f64` literals | Build f16 via `std.f16.from_bits` (tests) or cast from f32 |
| String `$`/`${}` interpolation requires `Show` | Custom structs need derive/impl `Show` | Derive `std.Show` on error/display types |
| `std.Vec` indexing traps; `pop`/`get` fail with `NotFound` | No `get` returning Option directly | Use `get_view`/`get_cloned` or check lengths; catch `NotFound` where needed |
| `std.hot` requires `Portable + Storable` payloads | Engine struct must satisfy structural traits (holds Vec/Map/scalars) | Engine fits these traits; `try_box_new_shared` verified in FFI build |
| No C++ exceptions/unwinding expectation | `@export` traps return codes; panic-like traps exit | All FFI funcs return status codes and avoid traps in normal paths |

## Toolchain discrepancy log

- None found between the Blood 0.0.26 skill snapshot and the installed compiler for features used.
- `blood lint --fix` did not remove the 95 `needless_clone` advice items; recorded as backlog.

## Additional limitations discovered during M1–M3

- Blood function-pointer fields cannot be placed in an Engine boxed via `std.hot`
  (`Portable + Storable` rejects closure/function-pointer elements). Workaround: dispatch slot
  ids (`u64`) mapped in `dispatch_invoke_slot`; backend slots extend that match.
- Stored function pointers cannot have `fails` rows; dispatch/FFI kernel handlers return
  `Result<Tensor, BtError>` values instead.
- Dispatching an op currently clones Tensor metadata into `DispatchArgs` because argument
  records own values; aliasing metadata views or passing references would need a different
  record encoding. Kept for correctness; optimize later.
- In-place binary ops are checked via the dispatched forward result and then copied into the
  destination; this performs an extra temporary allocation. Direct fused kernels are planned.
- Sphinx docs inventory does not list some public attribute constants (e.g. `torch.float32`,
  `torch.strided`); generator keeps non-callable torch attributes public and applies the
  documented-name check to callables/classes.
