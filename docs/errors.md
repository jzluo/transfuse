# Errors

| In Blood | In Python |
|---|---|
| `fail` with your own type | an exception class of the same name. An enum's variant is in `.variant`, and the fields are attributes |
| your own type named after a built-in exception, such as `ValueError` | a subclass of that exception, with its `message` field as the message |
| `python.Error` | the original exception |
| `std.sys.IoError` | `OSError`, or the subclass that fits, such as `FileNotFoundError` |
| `std.Malformed`, `std.NotFound`, `std.Overflow` | `ValueError`, `LookupError`, `OverflowError` |
| a failed `requires` precondition | `ValueError` |
| a trap, which is a bug in the Blood code | `IndexError`, `OverflowError`, `ZeroDivisionError`, `AssertionError`, `MemoryError` or `RuntimeError` |

```blood
namespace store

/// @python class SoldOut(LookupError)
pub struct SoldOut { pub item: str, pub until: Option<str> }

pub fn buy(item: str, count: i64) -> i64 fails { SoldOut } requires count > 0 {
    if item == "tea" { fail SoldOut { item: item.clone(), until: .Some("Monday") } }
    count * 3
}

pub fn third(xs: Vec<i64>) -> i64 { xs[2] }
```

```python
import transfuse
import store

try:
    store.buy("tea", 1)
except store.SoldOut as error:
    print(error.until)
store.buy("tea", 1)  # raises LookupError
store.buy("milk", 0)  # raises ValueError
store.third([1, 2])  # raises IndexError
```

The traceback of a trap ends at the line of Blood that caused it:

```
  File "/home/you/store.blood", line 11, in third
    pub fn third(xs: Vec<i64>) -> i64 { xs[2] }
IndexError: index 2 out of bounds for len 2
```

A trap leaks the memory allocated for that call, and a method that traps while changing an object
invalidates that object permanently. The same applies if a callback that isn't allowed to fail
raises an exception. Use `fails` for expected errors.
