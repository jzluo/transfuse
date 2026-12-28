# What can cross

| Blood | From Python | To Python |
|---|---|---|
| `i8` to `i64`, `u8` to `u64` | `int`, checked to be in range | `int` |
| `f16`, `f32`, `f64`, `bool` | `float`, `bool` | `float`, `bool` |
| `nd.Complex64`, `nd.Complex128` | `complex` | `complex` |
| a [C struct with `re` and `im`](arrays.md#complex-numbers-from-other-libraries) | `complex` | `complex` |
| `std.bigint.BigInt` | `int` of any size | `int` |
| `exact.Fraction`, `exact.Decimal` | `fractions.Fraction`, `decimal.Decimal` | the same |
| `str` | `str`, copied | `str` |
| `[T]` of numbers | an array, `bytes` or other buffer, not copied; or a list, copied | `list`, or `bytes` for `[u8]` |
| `mut [T]` of numbers | a writable buffer, changed in place | |
| `Vec<T>` or `[T; N]` of numbers | the same as `[T]`, copied | `list`, or `bytes` for `u8` |
| `nd` views and arrays | see [Arrays](arrays.md) | a NumPy array |
| `Vec`, `std.VecDeque` | `list` or another sequence, copied | `list` |
| tuple | `tuple`, copied | `tuple` |
| `Map`, `std.OrderedMap`, `std.BTreeMap` | `dict`, copied | `dict` |
| `Set`, `std.BTreeSet` | `set`, copied | `set` |
| `Option<T>`, `std.Box<T>` | a `T` or `None`; a `T` | the same |
| structs and enums | see [Classes](classes.md) | |
| `type T = u64 where self <= 100` | an `int`. One that breaks the rule raises `ValueError` | `int` |
| `std.bytes.Bytes`, `std.path.OsPath` | `bytes`, a path | `bytes`, `Path` |
| `std.time.Date`, `TimeOfDay`, `DateTime` | `date`, `time`, `datetime` without a time zone | the same |
| `std.time.Timestamp` | a `datetime` with a time zone | a `datetime` in UTC |
| `std.time.Duration` | `timedelta` | `timedelta` |
| `nd.DateTime64`, `nd.TimeDelta64` | `datetime64[ns]`, `timedelta64[ns]` | the same |
| `std.Uuid` | `uuid.UUID` | the same |
| `std.sys.IpAddr`, `Ipv4Addr`, `Ipv6Addr` | `ipaddress.IPv4Address` or `IPv6Address` | the same |
| a closure such as `f64 -> f64` | any callable | |
| `python.Slice` | `slice` | `slice` |
| `python.Object`, `python.Kept` | anything | the same object |

A list, dict, set, mutable dataclass or owned `nd` array passed to a `mut` parameter is copied in,
and its changes are copied back. Default values and keyword arguments work as well.

Something that can't cross is left out of the module. Asking for it raises an `AttributeError` that
says why.

`nd`, `python` and `exact` come with transfuse. A single `.blood` file can use them right away. A
package lists them in its `package.blood`: `deps: [Dep { name: "nd" }]`, or
`Dep { name: "python", allow_ffi: true }`.
