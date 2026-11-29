# Development plan

This plan lists the work that is necessary to reach the goals in `README.md`. The eager
implementation comes first and must support the full array functionality. The lazy
implementation follows and must match the eager implementation.

The plan has nine parts.

1. [Progress](#progress) lists the stage branches, their pull requests and the notes for
   the next stage. [Current state](#current-state) lists what exists, the defects that
   were found, and the measurements that the decisions refer to.
2. [Design decisions](#design-decisions) contains the choices that apply to both
   implementations. Each decision has its reason and the alternatives that were
   rejected.
3. [Cleanup](#cleanup) contains stage 0. It moves the package to Python 3.12 and adds a
   type check to CI before the other work starts.
4. [Test strategy](#test-strategy) describes how the test suite grows with the new
   functions.
5. [Eager implementation](#eager-implementation) and
   [Lazy implementation](#lazy-implementation) contain the stages, with the
   implementation details per stage.
6. [Lazy implementation difficulties](#lazy-implementation-difficulties) lists the
   operations that are hard to implement lazily, each with a suggested solution.
7. [Performance improvements](#performance-improvements) lists the measured improvements
   of the existing code, and the benchmarks that show the scaling on large data sets.
8. [Indexed arrays](#indexed-arrays) describes a value array type with pending indices
   and chunks. [Deferred implementation](#deferred-implementation) describes the third
   implementation from G6, which gives a chain of label operations to the DataFrame
   backend as one query.
9. [Open questions](#open-questions) lists the choices that need a decision from the
   maintainer.

Statements about current behavior were checked with an experiment against commit
`2195794`, with Narwhals 2.18.1 and Polars. A statement about pandas, PyArrow, DuckDB or
`array-api-strict` was checked with that package installed next to the `dev` dependency
group. The type checker results were measured with ty 0.0.109. A code block in this plan
is a sketch that shows a structure. It is not final code.

## Progress

Each stage has its own branch. The branches are stacked, so the base of each pull
request is the branch of the previous stage. A stage is complete when its tests pass,
`ty check --error-on-warning` reports no diagnostics and its pull request is open.

| Stage | Branch                             | Base                               | Pull request                                   | Status   |
| ----- | ---------------------------------- | ---------------------------------- | ---------------------------------------------- | -------- |
| 0     | `cleanup-python-312-typing`        | `add-development-plan`             | [#1](https://github.com/nardi/polder/pull/1)   | Complete |
| 1     | `fix-defects-backend-independence` | `cleanup-python-312-typing`        | [#2](https://github.com/nardi/polder/pull/2)   | Complete |
| 2     | `add-accessors-and-conversions`    | `fix-defects-backend-independence` | [#3](https://github.com/nardi/polder/pull/3)   | Complete |
| 3     | `add-elementwise-functions`        | `add-accessors-and-conversions`    | [#4](https://github.com/nardi/polder/pull/4)   | Complete |
| 4     | `add-reductions`                   | `add-elementwise-functions`        | [#5](https://github.com/nardi/polder/pull/5)   | Complete |
| 5     | `add-axis-manipulation`            | `add-reductions`                   | [#6](https://github.com/nardi/polder/pull/6)   | Complete |
| 6     | `add-diff-function`                | `add-axis-manipulation`            | [#7](https://github.com/nardi/polder/pull/7)   | Complete |
| 7     | `add-linear-algebra`               | `add-diff-function`                | [#8](https://github.com/nardi/polder/pull/8)   | Complete |
| 8     | `fix-lazy-internal-structure`      | `add-linear-algebra`               | [#9](https://github.com/nardi/polder/pull/9)   | Complete |
| 9     | `add-lazy-protocol-parity`         | `fix-lazy-internal-structure`      | [#10](https://github.com/nardi/polder/pull/10) | Complete |
| 10    | `add-lazy-function-parity`         | `add-lazy-protocol-parity`         | [#11](https://github.com/nardi/polder/pull/11) | Complete |
| 11    | `add-backend-matrix`               | `add-lazy-function-parity`         | [#12](https://github.com/nardi/polder/pull/12) | Complete |
| 12    | `add-indexed-array`                | `add-backend-matrix`               | [#13](https://github.com/nardi/polder/pull/13) | Complete |
| 13    | `add-deferred-array`               | `add-indexed-array`                | [#14](https://github.com/nardi/polder/pull/14) | Complete |
| 14    | `add-numpy-protocols`              | `add-deferred-array`               | PR                                             | Complete |

### Stage 0

The package requires Python 3.12, and the generics use the PEP 695 syntax. The
`ValueArray` and `ValueNamespace` protocols are in `polder/protocols/value_array.py`.
`namespace_of` and `set_entries` in `polder/eager/value_array.py` contain the only
`cast` calls that connect the namespace and the `array-api-extra` types to the
protocols. `ty check --error-on-warning` reports no diagnostics in `src` and `tests`, a
CI job runs it, and `tests/typing` contains `assert_type` checks. The suite has 414
passing and 55 skipped tests.

The implementation differs from the text of [Cleanup](#cleanup) in five places.

1. The eager `AlignmentResults` is not generic. The lazy `AlignmentResults` and
   `ArrayAttributes` use a type parameter with the two constraints of the Narwhals frame
   type, because a bound with a union type does not match the signatures of Narwhals.
2. `ty` 0.0.109 overflows its stack when `isinstance` narrows a value of the protocol
   type to `LazyFrameLabeledArray`, or a value whose type is a type variable. The helper
   `implementation_of` in `polder/operations/implementation.py` takes an `object`, and
   the callers do not narrow. The lazy identity overload of `convert` is left out for
   the same reason. Stage 1 replaces both with `singledispatch`.
3. The results of the operators and of the unary functions have the type `Unknown`,
   because the functions that create them have no return type. The `singledispatch`
   functions of stage 1 and stage 3 get explicit signatures.
4. `Scalar` is a plain union and not a `type` alias, because `isinstance` does not
   accept a `type` alias.
5. The runtime check for NumPy and JAX arrays in `from_values_and_labels` is unchanged,
   so D5 remains for stage 1.

### Stage 1

D1 to D10 and D17 to D21 are corrected. Each defect has a regression test with its
identifier in the test name, in `tests/operations/test_defects.py`. The suite has 1041
passing and 69 skipped tests, and `array-api-strict` is in the `value_array_type`
fixture. `benchmarks/run.py` and a weekly workflow measure the scaling. At 1 000 000
entries, `x + x` takes 0.77 ms against 40 ms before, and `x + y` with equal label rows
takes 2.2 ms against 43 ms. A call of a jitted function in a chain takes 0.35 ms against
156 ms, and `x + x` with 1 000 entries takes 13 µs against 1056 µs.

The implementation differs from the text of
[Stage 1](#stage-1-defects-and-backend-independence) in nine places.

1. `labels_are_equal` compares the column order too, unless the argument
   `ignore_column_order` is `True`. Alignment passes `True`, and `Labels.__eq__` does
   not. A comparison of columns that raises an error counts as not equal, because the
   error type depends on the backend.
2. `Labels` has a `__ne__` method, because the `__ne__` of a tuple compares the frames
   with `==`. The `__hash__` method used a list and raised `TypeError`. It uses a tuple.
3. The join of the alignment also checks that the join has no more rows than the
   reference. A repeated row raises `DuplicateLabelError`. This is part of the check for
   unique labels from stage 5, which still has to add the stored state.
4. `matmul` promotes a vector with `array[None, :]` and `array[:, None]`, aligns the
   contracted axis and the stack axes with `align`, and calls `xp.matmul`. It removes
   the promoted axes afterwards.
5. A full slice in `__getitem__` does not index the label frame or the values.
6. `ArrayAxisIndices` is `SupportsIndex | slice | EllipsisType | None | ValueArrayT`.
7. The operators are explicit methods of `EagerFrameLabeledArray` and
   `LazyFrameLabeledArray`, so that their results have types. A unary operation has the
   protocol `UnaryOperation`, and the `singledispatch` registration is done at the end
   of the module of each array class with `register_operations` and
   `operations.align.register`.
8. `pivot` fills missing entries with `where` and not with `xpx.at`, so the helper
   `set_entries` is removed. `implementation_of` stays in
   `polder/operations/implementation.py` for `convert`.
9. The root package exports `abs` and `round`, and no longer exports `abs_` and
   `round_`. The `polder.operations.unary` module keeps the names with an underscore.

For the next stage, `ValueNamespace` in `polder/protocols/value_array.py` must get each
namespace function that a new function calls. A new function also needs an entry in
`CASES` in `tests/operations/cases.py`, or an entry in `EXCLUDED` with a reason. The
test `test_all_public_functions_have_a_case` fails otherwise.

### Stage 2

The accessors, the transposes, the scalar conversions and the functions of the stage are
in both array classes and in `polder.operations`. The suite has 1140 passing and 73
skipped tests.

The implementation differs from the text of
[Stage 2](#stage-2-accessors-and-conversions) in four places.

1. The lazy implementation has `ndim`, `device`, `size()`, `dtype()`, `T`, `mT` and the
   scalar conversions. `astype`, `to_device` and the like functions have no lazy
   implementation yet. They raise `NotImplementedError` with the name of the class, and
   stage 10 adds them.
2. The operations are typed stubs with the decorator `dispatched` from
   `polder/operations/dispatch.py`. An implementation registers its function with
   `register`. This is the pattern for each new operation, and
   `polder/operations/data_types.py` and `polder/operations/like.py` are examples.
3. `ValueNamespace` has `permute_dims`, `matrix_transpose`, `astype` and the like
   functions. A later stage adds the functions that it calls.
4. The lazy transposes use `swap_axes` in `polder/lazy/axes.py`. It renames the index
   columns in three steps and changes the axis numbers in the shape frame, so its cost
   does not depend on the number of entries.

An array with dimensions now raises `TypeError` for `bool(array)`, and an array with
zero dimensions converts to a Python scalar. A case in `tests/operations/cases.py` has
the fields `check_values` and `jit`. `empty_like` has `check_values=False`, because its
values are not defined.

### Stage 3

The function forms, the new binary functions, `clip`, `where` and `map_elementwise` are
in the eager implementation. The lazy implementation has the function forms of its
existing operators. The suite has 1602 passing and 73 skipped tests.

The implementation differs from the text of [Stage 3](#stage-3-elementwise-functions) in
five places.

1. An operation dispatches on the first argument that has a registered implementation
   and not on the first argument. A call such as `pld.add(1, array)` then works.
2. The function forms are in `polder/eager/binary.py` and `polder/lazy/binary.py`.
   `dispatch.function_form` turns the `NotImplemented` result of an operator function
   into a `TypeError`. The lazy binary operators return `NotImplemented` for an unknown
   operand, as the eager operators do.
3. The stub of `map_elementwise` is in `polder/operations/binary.py`, and its eager
   implementation is in `polder/eager/map.py`.
4. `is_scalar` in `polder/utils/scalars.py` is the check for a Python or NumPy scalar.
   `array_equal` compares arrays that cannot be NaN without `isnan`, because
   `array-api-strict` rejects `isnan` for booleans.
5. A case in `tests/operations/cases.py` has a field `domains` for inputs with different
   ranges. The cases of the operators have the prefix `operator_`. The shuffle test
   changes the order of each operand after the first in another way.

### Stage 4

The reductions, `argmin`, `argmax`, the cumulative functions and the `over` argument are
in the eager implementation. The lazy implementation has none of them yet. The suite has
2097 passing and 73 skipped tests, and Hypothesis is in the `dev` dependency group. At 1
000 000 entries in groups of 100, `sum` over a label column takes 25 ms with NumPy and
30 ms with JAX.

The implementation differs from the text of [Stage 4](#stage-4-reductions) in five
places.

1. The reductions are generated by `_generate_reduction` in `polder/eager/reductions.py`
   from a function of the array namespace and a function that reduces in groups. The
   group functions use `scatter_reduce` in `polder/eager/scatter.py`, and the group
   codes come from `group_labels` in `polder/eager/groups.py`.
2. `count_nonzero` is not in the array API. It sums the booleans of `x != 0` after a
   conversion to the default integer type, because `array-api-strict` has no sum of
   booleans.
3. `over` accepts one axis. It raises `ValueError` for more than one axis, for
   `keepdims` and for `axis`. `argmin` and `argmax` have no `over` argument, so they
   raise `TypeError`.
4. A scatter for `min` and `max` starts from the first entry of each group, and the
   padded form fills a missing cell with the first entry of its group, so that no
   identity value of the data type is necessary.
5. The default of `MAX_PADDING_FACTOR` is 8. It is a choice and not a measurement, so
   [open question 2](#open-questions) is still open.

`argmin`, `argmax` and the cumulative functions need an `axis` for an array that does
not have one dimension. Property tests are in `tests/operations/test_properties.py`.
Stage 5 adds the property tests for `concat`, `permute_dims` and the `pivot` round trip.

### Stage 5

The axis functions, `concat`, `stack`, `unstack`, `broadcast_arrays`, the check for
unique labels and the new `pivot` and `unpivot` are in the eager implementation. The
lazy implementation has none of them yet. The suite has 2214 passing and 73 skipped
tests. At 1 000 000 entries, `pivot` takes 39 ms against 125 ms, and `unpivot` takes 8.4
ms against 13.9 ms.

The implementation differs from the text of [Stage 5](#stage-5-axis-manipulation) in six
places.

1. `Labels` stores the state of the unique rows by the identity of the frame. `derive`
   creates labels from frames of other labels and keeps the state of a frame that is the
   same object. `ensure_unique` runs the check and stores the result.
   `select_along_axis` in `polder/eager/axes.py` is the one function that selects or
   reorders the entries of an axis with positions, and `flip`, `roll`, `take` and
   `sort_by_labels` use it.
2. An operation dispatches on the entries of a list or a tuple as well, so
   `concat([a, b])` works. A call with an empty list raises `ValueError`.
3. `pivot` does not call `ensure_unique`. The count of its codes finds a repeated row,
   and it raises `DuplicateLabelError`.
4. `unpivot` of axes that share a column name raises `ValueError`. The cross join of the
   earlier version added the suffix `_right` to such a column.
5. `concat` and `stack` do not mark the new frame as unique, and `concat` does not check
   its rows. A repeated position in `take` or in an index array clears the state.
6. A case in `tests/operations/cases.py` has the fields `build_labels` and
   `expected_labels` for functions whose labels are not a renaming of the input labels.
   `unstack` and `broadcast_arrays` return tuples, so they are in `EXCLUDED` and are
   tested in `tests/operations/test_axes.py`.

### Stage 6

`diff` is in the eager implementation, with the module `polder/eager/difference.py` and
the stub in `polder/operations/difference.py`. The lazy implementation has no `diff`
yet. The suite has 2250 passing and 73 skipped tests.

The implementation follows the text of [Stage 6](#stage-6-shape-changes). The result has
the sorted order of the label rows, and the function does not copy the values when the
axis is sorted already. The three case table entries use `build_labels` and
`expected_labels`, because the label columns of the differenced axis must be numeric.
`n=0` returns the same array, and an `n` that is larger than the axis gives an axis of
size 0. The Hypothesis test in `tests/operations/test_diff.py` checks the invariance
under the stored order.

### Stage 7

`matmul`, `tensordot` and `vecdot` are in the eager implementation, in
`polder/eager/products.py`. This completes the eager implementation of the plan. The
lazy implementation has none of the functions of the stages 3 to 7 except the function
forms of its operators. The suite has 2359 passing and 73 skipped tests.

The implementation differs from the text of [Stage 7](#stage-7-linear-algebra) in two
places. `matmul` is also a function, `pld.matmul`, with the case table entries of its
operator and its function form. `vecdot` passes the axis from the end to the array
namespace, because the array API accepts a negative axis only.

The eager implementation is now the reference for the label rules. The next stages are
the lazy stages 8 to 11, which need the internal structure of
[Stage 8](#stage-8-internal-structure) first.

### Stage 8

The lazy implementation has the structure of [Stage 8](#stage-8-internal-structure). The
defects D11 to D16 are corrected, and `tests/lazy/test_structure.py` has a regression
test for each. The suite has 2420 passing and 73 skipped tests. For an array with 1
million entries, `values()` takes 23 ms instead of 120 ms, and `(a + a).values()` takes
86 ms instead of 205 ms.

The implementation differs from the text of [Stage 8](#stage-8-internal-structure) in
six places.

1. `align` uses the label frame of the first array for all arrays on an axis. The result
   of `x + x` and the result of a later operation with `x` then have the same label
   objects, so the later operation adds no label join. An alignment adds four checks per
   other frame: the rows of the other frame are in the reference, the rows of the
   reference are in the other frame, the row counts are equal, and the reference has
   unique rows. The last check raises `DuplicateLabelError`.
2. `values()` collects the value frame and the shape frame in one `collect_all` call. A
   subscript collects the shape first, because the filter needs it. The shape is read
   with `_shape_from_frame` and not with a join, because a join of a Polars frame with a
   DuckDB frame is a type error.
3. A result is cast to the NumPy result data type only when that type has a Narwhals
   type. For `float16` the expression is not cast, so the backend decides the type.
4. The lazy `equals` and `__getitem__` still raise `NotImplementedError`. Stage 9 must
   evaluate `_validated` in `equals`, and it must keep the field `_checks` in the result
   of `__getitem__`.
5. The dev dependencies now contain `pyarrow`, `pandas` and `duckdb>=1.5.0,<2`. DuckDB
   2.0.1 fails in each Narwhals 2.18.1 join with a binder error, so the version is
   limited. Stage 11 adds the `frame_backend` fixture, and the tests of this stage use
   `pytest.importorskip` for these backends.
6. Only `+`, `pivot` and the transpose were verified with DuckDB. The other lazy
   operations are verified in the stages 9 to 11.

The functions that create frames inside operations, such as `pivot` and `unpivot`, still
use `frame_ns` and `_match_frame_kind`. They work with PyArrow and with DuckDB in the
tests, so no change is needed until a test fails.

### Stage 9

The lazy implementation has `__getitem__`, `equals`, `@` and `pld.matmul`, and all unary
functions for real values. `tests/operations/test_indexing.py` runs on both
implementations, and `tests/lazy/test_protocol.py` has the lazy tests. The case table
marks the new unary functions and the `matmul` cases as lazy. The suite has 2560 passing
and 73 skipped tests.

The implementation differs from the text of [Stage 9](#stage-9-protocol-parity) in six
places.

1. A new kind of check, `index`, raises `IndexError`. It covers an integer or an integer
   array outside of the axis, and a boolean array of the wrong length. A mapping that
   removes the axis uses the kind `value`. A slice with a non-negative start and stop
   and a positive step needs no size. Other slices use a count over the label frame. A
   negative integer or a negative position in an array uses a cross join with the
   one-row size of the axis.
2. `equals` matches label rows by their position in `__index`, because the join of
   Narwhals 2.18.1 has no option to match nulls. A null label is therefore equal to a
   null label, as in the eager method. The result of `equals` is a check of the kind
   `equality`, which is evaluated together with the checks of both arrays. A failed
   check of another kind raises its error.
3. `sign`, `trunc` and `isinf` are derived expressions, and not native ones. `sign`
   tests for NaN first, because Polars orders a NaN above all numbers. `conj` and `real`
   return the values, and `imag` returns zeros, because lazy arrays have no complex
   values.
4. `polder/lazy/native/` has `polars.py` and `duckdb.py` with the inverse trigonometric
   functions, the hyperbolic functions, `tan`, `log1p` and `expm1`. Both modules compute
   `log1p` and `expm1` with the form `ln(u) * x / (u - 1)`, which is accurate for small
   values. A backend without a module uses the derived form for `log1p` and `expm1`, and
   raises `NotImplementedError` for the other functions. DuckDB raises its own error for
   `tan` of an infinite value, and the test records this.
5. `matmul` uses `getitem` to add and remove the axis of a vector. `tensordot` and
   `vecdot` are still missing, and they belong to stage 10. `atan2`, `hypot`, `copysign`
   and `prod` also belong to stage 10.
6. `expand_ellipsis` is now public in `polder/eager/indexing.py`, and both
   implementations use it.

### Stage 10

The lazy implementation has every function of the case table, except `nextafter` and
`map_elementwise`. These two raise `NotImplementedError`, because they need an array
library. The case table marks all other functions as lazy, and the shared test also
compares the data type of the lazy result with the eager result. The tuple functions
`unstack` and `broadcast_arrays` have tests in `tests/lazy/test_functions.py`. The suite
has 2724 passing and 73 skipped tests.

The implementation differs from the text of [Stage 10](#stage-10-function-parity) in
eight places.

1. `polder/lazy/elementwise.py` has one function, `elementwise`, which all binary
   functions, `where`, `clip`, `vecdot` and `broadcast_arrays` use. It aligns the
   arrays, joins the value frames on the labeled axes, and casts the result to the data
   type that the NumPy function returns. An unlabeled axis broadcasts, because the join
   drops its index column. `atan2` uses a native expression with two columns.
2. A reduction is a `group_by` on the index columns that stay. A reduction without an
   axis that stays is a `select`. `prod` uses a native aggregation on Polars and DuckDB.
   NaN propagates in `min` and `max` with `when(is_nan.any()).then(sum)`, because the
   aggregations of Narwhals skip NaN. `over` numbers the groups in the order of their
   first row. `argmin` and `argmax` join the target position back to the values.
3. `result_dtype` in `polder/lazy/dtypes.py` calls the NumPy function with arrays that
   have one entry and ignores warnings. The old form raised for functions that need a
   larger shape.
4. The axis functions `permute_dims`, `moveaxis`, `expand_dims`, `squeeze`, `flip`,
   `roll`, `take` and `sort_by_labels` are in `polder/lazy/axes.py`. `flip`, `roll` and
   `sort_by_labels` create a `chosen` frame and pass it to `select_positions` in
   `polder/lazy/indexing.py`. `expand_dims`, `squeeze` and `take` use `getitem`. The
   function `squeeze` adds a check that the size is 1, and `flip` and `roll` add this
   check for an unlabeled axis. A descending `sort_by_labels` orders by the dense rank
   of each column in descending order, because the row index of Narwhals sorts in one
   direction only.
5. `concat` does not use offsets from the shape frames. It joins the label frames with a
   column for the source and numbers the rows in the order of the source and the old
   index. The same frame maps the old position of each value to the new position. The
   label columns and their data types are compared when the function is called.
   Unlabeled axes that are not joined must have the same size in all arrays, which a
   check verifies. `stack` uses `expand_dims` and sets the new index column to the
   number of the array. `unstack` collects the shape and indexes each entry.
6. `diff` ranks the label rows in the order of all label columns and the stored index.
   One window per application takes the differences of the values and of the label
   columns, with `order_by` on the rank. It removes the first `n` ranks and subtracts
   `n` from the rest.
7. `tensordot` renames the index columns to `__a`, `__b` and `__k` names, joins on the
   contracted names (a cross join without a contracted axis), and sums the products in a
   `group_by`. `vecdot` is the product of `elementwise` followed by `sum_` with the data
   type of the product.
8. `from_values_and_labels` created a wrong index frame when the number of entries
   equaled the number of axes, as for the shapes `(2, 1)` and `(1, 2)`. Polars read the
   square matrix of `from_numpy` by column. The index frames and the shape frame now use
   `from_dict`, and a test covers the case. The helpers `moveaxis_permutation` and
   `contracted_axes` in `polder/utils/axis.py` are shared by both implementations.

DuckDB gives the same results as Polars for the functions that were tried by hand. The
test `test_axis_functions_give_the_same_result_in_duckdb` covers eight of them. The
limits that remain are in the guide on lazy arrays. The stage 11 matrix has to run the
whole case table on DuckDB.

### Stage 11

The fixture `frame_backend` in `tests/conftest.py` has four values: Polars, pandas and
PyArrow label frames, and Polars label frames with DuckDB as the lazy engine. The shared
tests in `tests/operations/test_cases.py` use it in two ways. `test_reference_lazy` runs
each lazy case for each value, with the plans evaluated at the end and at each step.
`test_reference_label_frames` runs the eager case table with each type of label frame.
The suite has 4523 passing tests and 260 skipped tests.

The matrix showed seven causes of failures, and the implementation corrects them as
follows.

1. Narwhals defines `&`, `|` and `~` for booleans only. DuckDB treated integers as
   booleans, and PyArrow had no kernel for integers. The functions `bitwise_and`,
   `bitwise_or`, `bitwise_xor` and `bitwise_invert` are native expressions of DuckDB and
   PyArrow, and they apply to integer operands only. Other backends use the operator.
2. The operator `//` of DuckDB rounds integer quotients toward zero and does not round
   floating point quotients. DuckDB has the native expressions `floor_divide_integers`
   and `floor_divide_floats`.
3. `polder/lazy/native/pandas.py` and `polder/lazy/native/pyarrow.py` contain the
   functions of the stage 9 modules. An expression is a function of the frame that
   returns a column. `apply_to_columns` wraps the result as a lazy frame again, because
   Narwhals wraps a pandas frame and a PyArrow table as an eager frame.
4. The aggregations of PyArrow must be plain functions of one column. `NanAwareExtremum`
   counts the NaN values in a second column. The products of `matmul` and `tensordot`
   are a column before the sum, and the casts follow the aggregation.
5. A pandas column has one marker for NaN and for a null value, so the check for null
   values in `values` does not apply to pandas frames. A null value that an operation
   creates is returned as NaN.
6. The frames of `diff` on pandas changed the type of an integer label column to
   floating point, and `max_horizontal` changed the type of the size. Both are cast back
   to an integer type.
7. A window function with partitions is not supported on PyArrow tables in Narwhals
   2.18.1. `cumulative_sum`, `cumulative_prod` and `diff` of an array with more than one
   dimension raise `NotImplementedError`, and `LAZY_BACKEND_LIMITS` in
   `tests/operations/cases.py` records this. The two tests for a backend without native
   expressions now remove the native module of pandas with `monkeypatch`.

The two plans that raised a `BinderException` on DuckDB in the stage 8 measurements do
not occur in the case table any more. The cross join of the outer product and the cross
joins of the reductions pass.

### Stage 12

`IndexedArray` is in `polder.indexed`, and the subpackage does not import other modules
of polder. The class holds a tuple of chunks, the chunk axis and one optional map for
each axis. A map is a NumPy array of positions. The namespace is `IndexedNamespace`, and
`namespace_for` creates one for each buffer library, so `xp.float32` and `xp.asarray`
refer to the buffer library. `tests/utils.py` has `ValueArrayType.INDEXED`, which splits
the values into two chunks along the first axis, and `tests/conftest.py` sets
`min_chunk_length` to 0 for all tests. The suite has 5087 passing tests and 276 skipped
tests.

The implementation differs from the step list in the following ways.

1. `array-api-tests` is not run. The repository is outside of the scope of the GitHub
   access of the sessions. `tests/indexed/test_array.py` compares each rule with NumPy
   instead, and it covers indexing, operators, reductions, `take`, the axis functions
   and `concat`.
2. Dask is not in the fixture, because it is not a dependency of the project.
3. `from_polars` and the creation from a PyArrow chunked array are not added. The
   creation is `IndexedArray(buffers)` with arrays of a buffer library.
4. The rules per function cover the elementwise functions, `sum`, `prod`, `min`, `max`,
   `all`, `any`, `mean`, `take`, `concat`, `permute_dims`, `matrix_transpose`,
   `moveaxis`, `expand_dims`, `squeeze` and `flip`. All other functions use the fallback
   rule. `matmul`, `tensordot`, `vecdot`, `var`, `std`, `argmax`, `sort` and the
   cumulative functions copy the values.
5. The defaults of `min_chunk_length` are the values of the measurements in
   [Measurements](#measurements). They are not measured again with the class.
6. A binary operation keeps the maps when both arrays have equal maps and chunks with
   equal shapes. Otherwise it applies the maps and splits the arrays into the layout
   with the fewest chunks. A broadcast other than an array with zero dimensions computes
   the operands.
7. `IndexedArray` is a JAX pytree. The maps are static data, so `jax.jit` compiles again
   for other positions. A test counts one `gather` in the jaxpr of a chain of two index
   operations.
8. `__setitem__` computes the maps first, so the array has one chunk afterward. The
   attribute `at` returns a copy with `array_api_extra.at`.

The guide `docs/guide/indexed-arrays.md` and the API page `docs/api/indexed.md` describe
the type.

### Stage 13

`DeferredFrameLabeledArray` is in `polder.deferred`. The value arrays are the leaves of
a graph. Each axis has a Narwhals LazyFrame with the label columns, an `__order` column
and one position column for each gathered leaf axis. The nodes are `Gather`, `Constant`
and `Apply`. `Apply` runs the eager operation on eager arrays with dummy label frames. A
reduction moves the frame of the reduced axis to the closed frames. A join is a left
join on the label columns, and the position columns of the right frame get new names
when the two frames differ. The call of `compute` collects all frames and all checks
together, evaluates the graph and stores an eager array. The full suite has 6659 passing
tests and 280 skipped tests.

The implementation differs from the step list in the following ways.

1. The shared case table runs the deferred implementation with each frame backend and
   with each value array type. `tests/deferred/test_array.py` counts the collects with a
   patched `_collect`. A call of `values()` collects one time, and `labels()` does not
   gather values. `shape()` collects the row counts only.
2. The functions with a recorded rule are the elementwise functions, `where`, `clip`,
   `astype`, the `*_like` functions, the reductions without `over`, `permute_dims`,
   `moveaxis` and `matrix_transpose`. The indexing rules are an expression, a slice with
   a positive step, and an array of positions. All other functions use the fallback of
   evaluating the array, running the eager function and wrapping the result.
3. The alignment errors appear when the array is computed, not when the operation is
   called. The checks are the uniqueness of the labels, the row counts and the missing
   matches.
4. A deferred array is not a JAX pytree, and `jax.jit` does not accept it. The indexing
   of `values` does not use the labels.
5. The creation with `from_frame` raises `NotImplementedError`. The conversion from a
   lazy array works.
6. The test of the case table found an error in the eager implementation. An array of
   positions with negative entries raised an `AssertionError`. The eager `__getitem__`
   now checks the bounds and normalizes the negative positions. `test_indexing.py`
   covers this for all three implementations.

The benchmark `chain of filters` in `benchmarks/run.py` has four arrays with 1,000,000
entries. The eager implementation takes 270 ms and the deferred implementation takes 340
ms. Without the checks, the deferred implementation takes 53 ms. The expected gain of
four to five times is therefore only present without the checks. The checks join the
full frames to count rows and missing matches. The unique checks alone cost about 65 ms. A separate collect of each
frame is slower than `collect_all`, so the shared plan parts do help.

The option to skip the checks is not added, because the checks are the guarantee of the
alignment. A later change can try to make the checks cheaper.

The guide `docs/guide/deferred-arrays.md` and the API page `docs/api/deferred.md`
describe the type.
### Stage 14

The mixin `NumpyProtocolMixin` in `polder/numpy_protocol/mixin.py` defines
`__array_ufunc__`, `__array_function__` and the raising `__array__`. The module
`ufuncs.py` has the tables of ufunc names and `dispatch_ufunc`. The module
`functions.py` has the registry `FUNCTION_ADAPTERS`, one adapter for each NumPy
function, and `dispatch_function`. All three implementations inherit the mixin, and the
modules import `polder` when a function is called, so the subpackage has no import
cycle.

The full suite, with the docs tests, has 7347 passing tests and 282 skipped tests.

The implementation differs from the step list in the following ways.

1. The ufunc table has 64 ufuncs. The handler of `reduce` maps six ufuncs and uses the
   default `axis=0` of NumPy. The handler does not map `np.reciprocal`, `np.fmax`,
   `np.fmin`, `np.divmod`, `np.modf` and `np.vecdot`. A call with these ufuncs raises
   `TypeError` from NumPy.
2. The adapters have the parameters of the NumPy function. An argument that polder does
   not support raises `TypeError` with the name of the argument. The value `None` and
   `where=True` count as defaults.
3. A NumPy function that has no adapter raises `TypeError`. The message names the
   alternative of the table in [NumPy protocols](#numpy-protocols) for six functions and
   `np.<name>(array.values())` for all others.
4. `__array_function__` returns `NotImplemented` when an argument has a type that is
   neither a frame-labeled array nor a NumPy array.
5. `np.squeeze` without `axis` raises `TypeError`, because polder removes only axes that
   are named.
6. A NumPy array operand with more than zero dimensions makes NumPy raise `TypeError`
   with the message of NumPy. The dispatch does not add a message.
7. `np.nextafter` on a lazy array raises `NotImplementedError`, because the lazy
   implementation has no `nextafter`.

`tests/numpy_protocol/test_protocols.py` has a test for each ufunc and each adapter on
the three implementations. It compares the result with the NumPy call on the values.
Further tests cover the rejected arguments, the messages with alternatives, the
completeness of the tables, the dispatch under `jax.jit` and the plans of lazy arrays,
which are equal for `np.add` and `pld.add`. The test of D21 in `test_defects.py` now
expects the results of the polder functions. The guide `docs/guide/numpy-protocols.md`
describes the protocols.

The guide of stage 12 had a code block without the `continuation` tag, so the docs tests
failed. This branch corrects it.
## Goals from the README

| Id  | Goal                                                                                                                                                           |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| G1  | The `FrameLabeledArray` protocol mirrors the array API and adds label operations such as `align` and `pivot`. It is not a conforming array API implementation. |
| G2  | The eager implementation accepts each array that follows the array API. NumPy and JAX have tests and types.                                                    |
| G3  | The lazy implementation supports the full protocol and keeps all work in the DataFrame backend.                                                                |
| G4  | An operation has the same cost profile as the backend operation. Automatic alignment is the only exception, and the user can disable it.                       |
| G5  | The user can convert an array between the implementations.                                                                                                     |
| G6  | A third implementation holds eager values and applies index operations lazily.                                                                                 |
| G7  | All library code is typed, and backend libraries other than `narwhals` and `numpy` are imported dynamically.                                                   |

## Current state

### Feature coverage

| Area                                                   | Eager               | Lazy                               |
| ------------------------------------------------------ | ------------------- | ---------------------------------- |
| `from_values_and_labels`                               | NumPy and JAX only  | Yes, values are converted to NumPy |
| `from_frame`                                           | No                  | Yes                                |
| `values`, `labels`, `shape`                            | Yes                 | Yes                                |
| `__getitem__`                                          | Yes, with gaps      | No                                 |
| `equals`                                               | Yes                 | No                                 |
| `pivot`, `unpivot`                                     | Yes                 | Yes                                |
| `align`                                                | Yes                 | Yes, `check_only` has no effect    |
| Operators for arithmetic, bitwise logic and comparison | Yes                 | Yes                                |
| `__matmul__`                                           | Two dimensions only | No                                 |
| Unary functions                                        | 39                  | 22                                 |
| All other array API functions and accessors            | No                  | No                                 |
| Label frames from Polars and pandas                    | Yes                 | Yes                                |
| Label frames from PyArrow                              | Yes                 | Creation only                      |

### Defects

Each defect has an identifier that the stages refer to.

Defects in the eager implementation:

- **D1.** The binary operators convert a Python scalar to an array with `xp.full`. An
  `int8` array plus `1` returns `int64`, while NumPy returns `int8`.
- **D2.** `__getitem__` raises an error for `...` and for a boolean mask.
- **D3.** `__matmul__` raises an error for stacked matrices, and `__rmatmul__` does not
  exist.
- **D4.** The binary operators raise `NotImplementedError` for an unknown operand type.
  Python expects the return value `NotImplemented`, so that the other operand can handle
  the operation.
- **D5.** `from_values_and_labels` with `implementation=EAGER` raises
  `NotImplementedError` for an array that is not a NumPy or JAX array.
- **D6.** The index code uses NumPy extensions of the array API. With `array-api-strict`
  arrays, the binary operators, `__getitem__`, `align` and `__matmul__` raise
  `IndexError`, because an index tuple is shorter than the number of dimensions. `pivot`
  raises `ValueError`, because it calls `xp.take` with a two-dimensional index array.
  Unary functions, `unpivot` and `equals` work.
- **D7.** `align` joins the label frames and copies the values of each operand after the
  first, also when the labels are already equal. See [Measurements](#measurements).
- **D8.** A check with `auto_align(False)` costs more than an alignment, so the setting
  does not meet G4.
- **D9.** Most errors are raised as a bare `Exception`, so user code cannot catch an
  alignment error separately.
- **D10.** `align` is not exported from the `polder` package, while the README lists it
  as a generic operation.
- **D17.** `_align_labels` reads the result of a left join in row order. Polars only
  guarantees the row order of a join with its `maintain_order` argument, and Narwhals
  has no such argument. A left join of 2 000 000 shuffled rows kept the left order with
  the in-memory engine, and returned another order with the streaming engine.
- **D18.** An integer array index that is a JAX array raises `TypeError` with the
  message "cannot select rows using key of type 'jaxlib.\_jax.ArrayImpl'". The label
  frame is indexed with the array, and Narwhals does not accept a JAX array. Under
  `jax.jit`, a traced index array raises the same error. A NumPy index array works, also
  under `jax.jit`.
- **D19.** Under `jax.jit`, a call with an argument that has a new `Labels` object
  compares the label frames with `narwhals_df_equals`, which joins the frames. The
  result of a jitted function has a new `Labels` object, so a chain of jitted calls runs
  this join at each call. See
  [Label comparison under JIT compilation](#label-comparison-under-jit-compilation).
- **D20.** A NumPy scalar of another type than `np.float64` raises `NotImplementedError`
  as the operand of a binary operation. Examples are `np.float32(2)`, `np.int8(2)` and
  `np.int64(2)`. `np.float64` is a subclass of the Python `float`, so it works.
- **D21.** Some NumPy functions return a wrong result and raise no error. The array has
  none of the NumPy protocols, so NumPy handles it as a Python object.
  `np.ones(3) * array` returns an object array with three polder arrays, `np.sum(array)`
  returns `array` without a sum, and `np.asarray(array)` returns a zero-dimensional
  object array. See [NumPy protocols](#numpy-protocols).

Defects in the lazy implementation:

- **D11.** `config.auto_align` is ignored. Two lazy arrays with labels in a different
  order are aligned when the setting is `False`.
- **D12.** A binary operation on arrays with different labels returns an array whose
  `labels` call succeeds. Only `values` raises an error, with the message "Array has
  indices for which no value is stored".
- **D13.** `from_values_and_labels` raises an error for a zero-dimensional array.
- **D14.** With PyArrow label frames, each binary operation, `pivot` and `unpivot`
  raises `ArrowInvalid`. The index columns from `_create_index_df` are `uint32`, and the
  index columns from `with_row_index` are `int64`. PyArrow does not join columns of
  different types.
- **D15.** An `int8` array plus `1` returns `int64`, and a `bool` array plus a `bool`
  array returns `uint32`. The eager implementation returns `int8` after the correction
  of D1.
- **D16.** The lazy frames always use the backend of the label frames. A lazy engine
  such as DuckDB cannot be selected, because `nw.from_numpy` does not accept a backend
  that only has lazy frames.

### Measurements

The numbers are the mean of a few runs on one machine, so only the ratios are
meaningful.

Binary operation `x + y` on one-dimensional arrays with one integer label column:

| Case                                  | 1 000 entries | 1 000 000 entries |
| ------------------------------------- | ------------- | ----------------- |
| NumPy on the bare values              | 0.002 ms      | 1.0 ms            |
| Eager, `auto_align` on, labels equal  | 0.9 ms        | 43 ms             |
| Eager, `auto_align` off, labels equal | 1.5 ms        | 138 ms            |
| Eager, `x + x`                        | 0.8 ms        | 40 ms             |
| Lazy, plan and `values()`             | 4.7 ms        | 121 ms            |
| Lazy, `values()` without an operation | 1.1 ms        | 45 ms             |

Label equality check on two frames with 1 000 000 rows and two columns:

| Method                                                     | Time   |
| ---------------------------------------------------------- | ------ |
| `narwhals_df_equals`, which uses a full join               | 133 ms |
| Comparison per column with `Series.__eq__` and a null mask | 5.6 ms |

Steps of the eager alignment for `x + x`, with one integer label column and 1 000 000
entries:

| Step                                                             | Time    |
| ---------------------------------------------------------------- | ------- |
| Left join and `to_numpy` through Narwhals, as in `_align_labels` | 41.8 ms |
| The same join in Polars, without Narwhals                        | 42.2 ms |
| The Polars join only                                             | 38.8 ms |
| Polars `with_row_index` and `to_numpy`                           | 0.6 ms  |
| NumPy integer array index of the values                          | 1.4 ms  |
| NumPy addition                                                   | 0.8 ms  |

The Polars join has no fast path for frames with equal rows. It builds a hash table on
one frame and probes it with the other. A frame in a shuffled order costs the same, 37.5
ms. With one string column, the join takes 79 ms.

Label comparison on one column with 1 000 000 rows:

| Method                                 | Integer column | String column |
| -------------------------------------- | -------------- | ------------- |
| `pl.DataFrame.equals`                  | 0.7 ms         | 2.6 ms        |
| Comparison per column through Narwhals | 1.5 ms         | 3.0 ms        |
| Polars left join                       | 38.8 ms        | 79 ms         |

Copies of the values:

| Case                                                                     | Time   |
| ------------------------------------------------------------------------ | ------ |
| 1-D, 1 000 000 entries, integer array index                              | 1.4 ms |
| 1-D, check if an index array equals `arange(n)`                          | 1.1 ms |
| 2-D, 1000 by 1000, NumPy, two gathers in sequence, one per axis          | 5.7 ms |
| 2-D, 1000 by 1000, NumPy, one gather with `np.ix_`                       | 4.8 ms |
| 2-D, 1000 by 1000, JAX under `jax.jit` on CPU, two gathers in sequence   | 1.8 ms |
| 2-D, 1000 by 1000, JAX under `jax.jit` on CPU, one gather with `jnp.ix_` | 0.6 ms |

The compiled program for the two JAX gathers in sequence contains two gather operations,
so XLA does not combine them.

Size of the XLA executable under `jax.jit` for a one-dimensional array with 100 000
entries, with the position maps as NumPy arrays from the Python scope:

| Case                                               | Serialized executable |
| -------------------------------------------------- | --------------------- |
| 4 gathers in sequence, one map each                | 1 142 kB              |
| 1 gather with the 4 maps combined into one         | 289 kB                |
| 4 gathers in sequence, maps passed as arguments    | 10 kB                 |
| 2-D, 1000 by 1000, one gather per axis in sequence | 10.5 kB               |
| 2-D, 1000 by 1000, one gather with `np.ix_`        | 10.6 kB               |

Chain of `k` additions on a 300 by 300 array:

| `k` | Eager  | Lazy   |
| --- | ------ | ------ |
| 1   | 1.5 ms | 20 ms  |
| 4   | 6.8 ms | 41 ms  |
| 8   | 69 ms  | 603 ms |

Five conclusions follow from these numbers.

1. In the eager implementation, the label work costs about 40 times more than the array
   operation, also for `x + x`. This is the largest gap to G4.
2. The setting that should remove the alignment cost makes the operation three times
   slower.
3. The lazy implementation has a fixed cost of about 45 ms per million entries for
   `values()`, because it joins the values onto a dense index and sorts them.
4. The Polars join is about 90 percent of the eager alignment cost, and Narwhals adds no
   cost that can be measured. The join must be avoided, because it cannot be made faster
   from polder.
5. A gather that combines two reorders is faster than two gathers in sequence, with
   NumPy and with JAX under `jax.jit`. Under `jax.jit`, each position map is also stored
   in the executable, so combined maps also make the executable smaller. See
   [Gains of pending operations](#gains-of-pending-operations).

## Design decisions

### Array API relation

polder mirrors the array API and does not conform to it. A function keeps the name, the
arguments and the value semantics of the array API function when a label rule exists for
it. The protocol deviates in three places.

1. An accessor that can start a computation is a method, as `shape()` is. In the lazy
   implementation, such a call can collect a frame. An accessor that never starts a
   computation, such as `ndim`, `device` and `T`, is a Python property.
2. A function has extra arguments when the labels of the result need them.
3. A function without a label rule is left out. See
   [Functions without labels](#functions-without-labels).

As a consequence, `polder` is not an array namespace, and `__array_namespace__` is not
planned. A library that accepts array API arrays does not accept a frame-labeled array.
The user passes `array.values()` to such a library and adds the labels to the result.
NumPy is a separate case, see [NumPy protocols](#numpy-protocols).

### NumPy protocols

NumPy calls a protocol method of an argument when the argument has one. An argument
without these methods is a Python object for NumPy, and NumPy does not raise an error.
The following results were measured with NumPy 2.4.4 on an `EagerFrameLabeledArray`.

| Call                 | Result                                            |
| -------------------- | ------------------------------------------------- |
| `np.ones(3) * array` | An object array that contains three polder arrays |
| `np.sum(array)`      | `array`, without a sum                            |
| `np.asarray(array)`  | A zero-dimensional object array                   |
| `np.sin(array)`      | `TypeError`                                       |
| `np.int8(2) * array` | `NotImplementedError`, see D20                    |

The first three results are wrong and raise no error, see D21. The table shows the
protocols and the decision for each one.

| Protocol                                                     | Used by                                          | Decision                                                                        |
| ------------------------------------------------------------ | ------------------------------------------------ | ------------------------------------------------------------------------------- |
| `__array_ufunc__`                                            | NumPy ufuncs, such as `np.sin(array)`            | Implemented, see below.                                                         |
| `__array_function__`                                         | NumPy functions, such as `np.sum(array, axis=0)` | Implemented for each function that has a polder function with the same meaning. |
| `__array__`                                                  | `np.asarray` and `np.array`                      | Raises `TypeError`, because a conversion drops the labels.                      |
| `__array_namespace__`                                        | The array API namespace                          | Not defined. See the text above.                                                |
| `__jax_array__`, `__dlpack__`                                | Conversion in JAX and in DLPack                  | Not defined, for the same reason as `__array__`.                                |
| `__array_priority__`, `__array_wrap__`, `__array_finalize__` | Subclasses of `np.ndarray`                       | Not applicable.                                                                 |

JAX has no dispatch protocol for a custom container. `jnp.sin(array)` raises `TypeError`
today, and this does not change. The protocols therefore give NumPy functions the polder
semantics, and a user of JAX calls the functions of `polder`.

A prototype on `EagerFrameLabeledArray` gave six results.

1. `np.sin(array)` returned the result of the polder function, with NumPy values, with
   JAX values and inside `jax.jit`. The dispatch took 0.7 µs more than a direct call,
   3.4 µs against 2.7 µs.
2. `np.add(array, other)` aligned the operands when the labels of `other` were shuffled.
3. A handler that called `operator.mul` for `np.float64(2) * array` recursed until
   `RecursionError`. The NumPy scalar calls the ufunc again, and the ufunc calls the
   handler. A handler that calls the dunder methods or the polder function does not
   recurse.
4. A handler that returned `NotImplemented` for a NumPy array operand with more than
   zero dimensions made `np.ones(3) * array` raise `TypeError`. A NumPy array has no
   labels, so no rule for the labels of the result exists.
5. With `__array_function__` that returned `NotImplemented`, `np.sum(array)` raised
   `TypeError` instead of returning `array`.
6. An `__array__` method that raises `TypeError` made `np.asarray` and `np.array` raise.

The smaller change is `__array_ufunc__ = None` and the raising `__array__`. With these
two, `np.sum`, `np.sin`, `np.concatenate` and `np.asarray` raised `TypeError`, and
`np.ones(4) * array` raised the error of the binary operator. This ends the wrong
results of D21 and is part of stage 1. Stage 14 replaces `__array_ufunc__ = None` with a
handler.

The handler for `__call__` maps the name of a ufunc to the polder function with the same
name. The handler for `reduce` maps six ufuncs to reductions. These are `np.add` to
`sum`, `np.multiply` to `prod`, `np.logical_and` to `all`, `np.logical_or` to `any`,
`np.minimum` to `min` and `np.maximum` to `max`. It accepts the arguments `axis` and
`keepdims`. All other methods and the arguments `out`, `where`, `dtype` and `casting`
return `NotImplemented`, and NumPy raises `TypeError`. A NumPy scalar is a scalar
operand.

The `__array_function__` method has a registry. An entry is a small adapter that
converts the NumPy arguments to the arguments of the polder function. Examples are
`ddof` to `correction`, and `np.concatenate` to `concat`. A NumPy function that has no
polder function raises `TypeError` with the alternative, as in the examples below.

| NumPy function            | Alternative named in the message                        |
| ------------------------- | ------------------------------------------------------- |
| `np.sort`                 | `sort_by_labels`, see [Sort functions](#sort-functions) |
| `np.argsort`              | `np.argsort(array.values())`                            |
| `np.nonzero`, `np.unique` | The same function on `array.values()`                   |
| `np.reshape`              | `pivot` and `unpivot`                                   |

The benefit is that NumPy code runs on a labeled array and that the wrong results end.
The cost is one adapter for each function, in addition to the polder function. Both
implementations get the protocols, because the handlers call the dispatching functions
of `polder.operations`. The protocols are not part of the goals, so stage 14 comes after
the functions that it maps.

The protocols are part of the package, in the subpackage `polder/numpy_protocol/`. The
mixin class `NumpyProtocolMixin` defines the three methods, and both array classes
inherit it. The other modules of the subpackage contain the handlers and the registry,
so the array classes have no NumPy-specific code. A mixin with `__array_ufunc__ = None`
and the raising `__array__` was tested with a frozen dataclass that is a JAX pytree.
NumPy raised `TypeError` for `np.sin`, `np.asarray` and `np.ones(3)` times the instance,
and `jax.jit` worked.

### Function location

The protocol contains the special methods, the accessor methods, `equals`, `pivot` and
`unpivot`. All other functions are free functions in `polder.operations`, which the
`polder` package exports again.

The reason is the statement in the README that a change of the protocol is significant.
A third-party implementation of the protocol must then only provide the methods, and it
can register the free functions one at a time. The array API has the same division
between array methods and namespace functions, so user code that mirrors array API code
has the same form.

The rejected alternative is a method for each function, such as `array.sum(axis=0)`. It
makes the protocol about 100 members larger, and each new function breaks each
implementation outside of the package.

### Operation dispatch

The functions in `polder.operations` select an implementation with `isinstance` chains.
Each function becomes a `functools.singledispatch` function. An implementation registers
its own function in its own subpackage. This was tested with `EagerFrameLabeledArray`.

```python
# polder/operations/reductions.py
@singledispatch
def sum_(array: FrameLabeledArray, /, *, axis: AxisArgument = None, keepdims: bool = False):
    raise NotImplementedError(f"`sum` is not implemented for {type(array).__name__}.")

# polder/eager/reductions.py
@operations.sum_.register
def _(array: EagerFrameLabeledArray, /, *, axis=None, keepdims=False): ...
```

A function with more than one array argument dispatches on the first array. The eager
and lazy functions raise `TypeError` when the other arrays have another implementation.
A mix of implementations is not converted automatically, because a conversion from lazy
to eager collects the plan, and that cost must be visible in user code.

The registration must not create an import cycle. `polder/__init__.py` imports
`polder.operations` first and the implementation subpackages second, and only the
implementation subpackages import `polder.operations`.

### Function names

An operation in `polder.operations` has a trailing underscore when its array API name is
also a Python builtin. The names are `abs_`, `round_`, `sum_`, `min_`, `max_`, `all_`,
`any_` and `pow_`. The definition has no alias, and no module of the package shadows a
builtin. The module `polder/__init__.py` exports the plain names, as in
`from polder.operations import sum_ as sum`. A user then writes `pld.sum` after
`import polder as pld`. A user who writes `from polder import *` shadows the builtins,
so the documentation does not recommend it. The root package no longer exports `abs_`
and `round_`, and the change has no deprecation warning.

### Axis arguments

An `axis` argument accepts an integer, and a negative integer counts from the last axis.
One helper `normalize_axis(axis, ndim)` in `polder/utils/axis.py` converts the argument
and raises `IndexError` for a value outside of the range. Both implementations use it,
because the number of dimensions is known without a computation in both.

A function that reduces more than one axis accepts a tuple of integers. `axis=None`
selects all axes.

### Label rules

Each function needs a rule for the labels of its result. The table gives the proposed
rule per function category.

| Category         | Functions                                                                        | Labels of the result                                                                                                                                                                                      |
| ---------------- | -------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Elementwise      | Unary and binary functions, `clip`, `where`                                      | Unchanged after alignment                                                                                                                                                                                 |
| Reduction        | `sum`, `prod`, `mean`, `min`, `max`, `std`, `var`, `all`, `any`, `count_nonzero` | The reduced axis is removed. With `keepdims=True`, it becomes an unlabeled axis of size 1. With `over`, only the listed label columns are removed, see [Reductions over labels](#reductions-over-labels). |
| Index reduction  | `argmin`, `argmax`                                                               | As a reduction. The values are integer positions.                                                                                                                                                         |
| Cumulative       | `cumulative_sum`, `cumulative_prod`                                              | Unchanged. The accumulation follows the stored order. `include_initial=True` adds an entry without a label, so it is not supported.                                                                       |
| Axis order       | `permute_dims`, `moveaxis`, `matrix_transpose`, `T`                              | The label frames are permuted with the axes.                                                                                                                                                              |
| Order in an axis | `flip`, `roll`, `take`                                                           | The label frame is reordered with the values. `take` needs a concrete index array.                                                                                                                        |
| Order by labels  | `sort_by_labels`                                                                 | The positions come from the label columns. The label frame and the values are reordered with them.                                                                                                        |
| Size-1 axes      | `expand_dims`, `squeeze`                                                         | An unlabeled axis is added or removed. `squeeze` of a labeled axis is an error.                                                                                                                           |
| Combination      | `concat`                                                                         | The label frames of the axis are concatenated. All other axes are aligned.                                                                                                                                |
| Combination      | `stack`                                                                          | A new axis is added. Its labels come from a new `labels` argument.                                                                                                                                        |
| Contraction      | `matmul`, `tensordot`, `vecdot`                                                  | The contracted axes are aligned and removed. The other label frames are kept in order.                                                                                                                    |
| Shape change     | `diff`                                                                           | See [Shape changes](#shape-changes).                                                                                                                                                                      |
| Sort by values   | `sort`, `argsort`, `searchsorted`, `take_along_axis`                             | Not supported. See [Label actions](#label-actions).                                                                                                                                                       |
| Value-dependent  | Boolean mask from values, `nonzero`, `unique_*`                                  | Not supported. See [Shapes that depend on values](#shapes-that-depend-on-values).                                                                                                                         |
| Creation         | `zeros_like`, `ones_like`, `full_like`, `empty_like`                             | The labels of the input array                                                                                                                                                                             |
| Conversion       | `astype`, `__bool__`, `__int__`, `__float__`, `__complex__`, `__index__`         | Unchanged. The scalar conversions need a zero-dimensional array.                                                                                                                                          |

The general principle is that a label row stays with its entries. When the entries of an
axis are combined into one entry, the label has no meaning and the axis becomes
unlabeled or is removed. This principle gives the rules for the reductions and for
`keepdims`. An unlabeled axis of size 1 is also the axis that a binary operation
broadcasts, so `array - mean(array, axis=0, keepdims=True)` works without extra code.

`argmin` and `argmax` return positions, as in the array API. A position refers to the
stored order of the label rows of the input array, so it is only valid for that array.
Equal extreme values give the first position in this order. A function cannot return the
label row of the extreme entry as a label frame, because the frame would depend on the
values. The user reads the row with `array.labels()` outside of `jax.jit`.

### Reductions over labels

A reduction accepts the argument `over` as an alternative to `axis`. It is a mapping
from an axis to a list of label columns of that axis. `sum(array, over={0: ["year"]})`
sums the entries that have equal values in the other label columns of axis 0, and it
removes the column `year`. The result has one row for each unique combination of the
remaining columns, in the order of first appearance in the stored order. When the list
contains all columns of the axis, the result is equal to a reduction with `axis=0`. The
arguments `over` and `axis` exclude each other, and the function raises `ValueError` for
both.

The result is equal to a `pivot` of the listed columns and a reduction along the new
axis. This holds when the `pivot` has no missing entry. The labels of the result follow
from the labels of the input, so the shape is static under `jax.jit`. The label rows of
the result are unique by construction. `argmin` and `argmax` do not accept `over`,
because a position in a group has no meaning for the label rows of the result.

The eager implementation computes a group code for each entry along the axis, with one
code for each unique combination of the remaining columns. The codes come from the
DataFrame backend, with the method of [P2](#p2-pivot-with-codes-and-a-scatter). A
scatter then combines the entries of each group. The array API has no scatter that
accumulates, so `scatter_reduce` in `polder/eager/value_array.py` selects the operation
by the namespace of the values.

| Namespace | `sum`, `prod`, `min` and `max`                                  |
| --------- | --------------------------------------------------------------- |
| NumPy     | `np.add.at`, `np.multiply.at`, `np.minimum.at`, `np.maximum.at` |
| JAX       | `x.at[codes].add`, `.multiply`, `.min` and `.max`               |
| Other     | A padded dense reduction, which uses only array API functions   |

`mean` is the sum divided by the group sizes. `std` and `var` use the mean and a second
scatter. `all`, `any` and `count_nonzero` use the same scatters on integer values.

For 1 000 000 entries in 1 000 groups, `sum` took 1.7 ms with `np.add.at` and 10.4 ms
with the padded form. With JAX on CPU, the scatter took 1.8 ms and the padded form took
3.7 ms. With 10 groups, the JAX scatter took 2.1 ms and the padded form took 1.7 ms.
`np.minimum.at` took 2.1 ms and `np.maximum.at` took 2.3 ms. With 1 000 groups, the JAX
scatters for `min` and `max` were about 1.5 times faster than the padded form. A scatter
along an axis of a two-dimensional array gave the same values as `np.bincount` on each
row, with NumPy and with JAX.

The padded form builds a matrix of positions with one row for each group and one column
for each member. It gathers the values with `take`, and it replaces the missing members
of a short group with the identity value of the reduction. It then reduces along the
member axis. A prototype returned the same values as the Polars `group_by` for `sum`,
`prod`, `min`, `max` and `mean`. It used NumPy values, JAX values and `jax.jit`. The
matrix has one cell for each member and group, padded to the largest group. For groups
of equal size, this is the number of entries. For one group of 1 000 000 entries and 999
groups of one entry, it is about 999 000 000 cells. The padded form raises `ValueError`
when the matrix exceeds a factor times the number of entries, see
[open question 2](#open-questions). The scatters and the lazy implementation have no
such limit.

`xpx.at(...).add` cannot be the scatter, because its result depends on the namespace.
For NumPy, `xpx.at` copies the array and runs `x[idx] = x[idx] + y`. This gathers the
old values, adds, and writes the sums back, so the last write wins for a repeated index.
JAX calls its own scatter operation, which accumulates. For the codes `[0, 1, 0, 2, 1]`
and the values `[1, 2, 3, 4, 5]`, NumPy returned `[3, 5, 4]` and JAX returned the sums
`[4, 7, 4]`. NumPy also returned `[3, 5, 4]` for `min`, where the minima are
`[1, 2, 4]`. The documentation of `xpx.at` in version 0.7.2 does not mention repeated
indices. `xpx.at(...).set` with unique indices is correct, and `pivot` keeps using it.

### Label actions

Two rules apply to each function that moves, combines or removes entries along an axis.

1. The action on the labels matches the action on the values. A function that reorders,
   selects, combines or removes entries applies the same action to the label frame of
   the axis. A function with no such action on the labels is not supported.
2. The order and the content of the labels do not depend on the values. The labels of a
   result follow from the labels of the inputs and from the arguments of the call. This
   extends [Shapes that depend on values](#shapes-that-depend-on-values) from the shape
   to the order of the label rows.

A labeled array has no fixed stored order, because an alignment can reorder its rows. A
function whose values depend on the stored order gives different results for two arrays
that are equal after alignment. `diff` sorts by the label columns, so its result does
not depend on the stored order. `cumulative_sum`, `cumulative_prod`, `argmin`, `argmax`
and an index with positions use the stored order, and the documentation of each one
states this. The user calls `sort_by_labels` first when the order must follow the
labels.

The table shows the result of the two rules for each function.

| Functions                                                                   | Action on the labels                                                     | Result                                                |
| --------------------------------------------------------------------------- | ------------------------------------------------------------------------ | ----------------------------------------------------- |
| Elementwise functions, `where`, `clip`, `astype`                            | None, because each entry stays at its label                              | Supported                                             |
| Reductions, `argmin`, `argmax`, `matmul`, `tensordot`, `vecdot`             | The entries of the axis combine into one entry, so the axis is removed   | Supported. `argmin` and `argmax` return positions.    |
| `permute_dims`, `moveaxis`, `flip`, `roll`, `take`, an index with positions | The same permutation or the same positions apply to the label frame      | Supported. An index array must be concrete.           |
| `concat`, `stack`, `unstack`, `expand_dims`, `squeeze`, `broadcast_arrays`  | The label frames combine in the same way                                 | Supported                                             |
| `cumulative_sum`, `cumulative_prod`                                         | None, because each entry stays at its label                              | Supported. The accumulation follows the stored order. |
| `diff`                                                                      | The two rows of each pair combine, so each label column is diffed        | Supported. See [Shape changes](#shape-changes).       |
| `sort`, `argsort`                                                           | The permutation depends on the values                                    | Not supported                                         |
| `searchsorted`, `take_along_axis`                                           | No action on the label frame matches                                     | Not supported                                         |
| Boolean mask from values, `nonzero`, `unique_*`                             | The shape depends on the values                                          | Not supported                                         |
| `map_elementwise`                                                           | None, and polder cannot check that the function acts on each entry alone | Supported. The name states the contract.              |

Because each label row moves with its entry, `flip` and `roll` only change the stored
order. A difference such as `array - roll(array, 1)` is zero after alignment, which was
tested with a reorder that moves the labels together with the values. The function that
relates an entry to its neighbor is `diff`.

`map_elementwise` is the one function whose action on the entries polder cannot check. A
function such as `jnp.sort` keeps the shape and moves the entries, so a check of the
shape does not find the error. The name states that the function must act on each entry
alone. The explicit form
`from_values_and_labels(function(array.values()), array.labels())` is for a function
that is not elementwise, and the user then states the labels in the code. It was tested
with NumPy values, with JAX values and under `jax.jit`.

The rules apply to the functions of polder. They do not stop the user from an explicit
index. The expression `array[np.argsort(array.values())]` returns the entries in the
order of the values together with their labels. This works with NumPy and JAX values
outside of `jax.jit`, and it was tested. A concrete JAX index array works after the
correction of D18.

### Shape changes

`diff` along an axis with `k` entries returns `k - 1` entries. Each result entry
combines two entries, so the labels of the two rows must combine in the same way. The
function therefore applies the difference to all label columns of the axis. Each label
column must have an integer, floating point, date, datetime or duration type. A string
or boolean column raises `TypeError` before the computation, because Polars raised an
error for the difference of these types. An unlabeled axis raises `UnlabeledAxisError`.

The function has three steps.

1. It sorts the label frame by all its columns, in the order of the columns, and it
   reorders the values in the same way. The rows of a label frame are unique, so the
   order is defined. The result does not depend on the stored order, so shuffled labels
   give the same labeled array.
2. It computes the difference of the values with `xp.diff` and the difference of each
   label column. With Polars, the difference of two dates or datetimes is a duration.
3. With the argument `n`, it applies the differences `n` times to the sorted values and
   label columns, without a new sort.

A user who needs the difference of one column only reshapes the array first. `pivot`
moves the other label columns to another axis, so that the diff axis has only the column
to difference. The `prepend` and `append` arguments of the array API are left out, and a
`prepend` is a `concat` before the call.

The difference of a regular grid repeats, so the label rows of the result can repeat.
The uniqueness state of the result is then unknown, and a join raises
`DuplicateLabelError`. Arrays with equal label frames combine without a join, see
[Label identity](#label-identity).

### Sort functions

`sort` and `argsort` are not supported. The permutation depends on the values, so the
order of the label rows would depend on the values. This breaks rule 2 of
[Label actions](#label-actions). A rank column in place of the labels was rejected. Each
entry loses its label, and rule 1 has no matching action on the labels.

The function `sort_by_labels(array, axis, by, descending=False)` sorts one axis by label
columns. The positions come from the label frame, so the function works under `jax.jit`.
A tie in the columns `by` keeps the stored order. The user who needs the order of the
values uses the explicit index from [Label actions](#label-actions).

### Shapes that depend on values

No function returns an array whose shape or labels depend on the values of an array. The
shape and the labels of a result can depend on the labels, the shapes and the arguments
of the call. The order of the label rows is part of the labels, so no function sorts by
values. The rule applies to all implementations, so that each implementation has the
same functions.

The reason is `jax.jit`. Under `jax.jit`, the label frames are static metadata and the
values are traced, so the shape of each result must follow from the metadata. With this
rule, each function works on eager JAX arrays inside a traced function. The existing
eager operations work under `jax.jit` and `jax.grad`, which was tested for a binary
operation and for an index with a mapping.

A shape that depends on labels is allowed, because the labels are known during tracing.
An index with a label expression, such as `array[nw.col("year") > 2020]`, filters the
label frame during tracing and gathers the values with the positions of the selected
rows.

The rule removes the following functions.

| Function                                                                  | Alternative                                                                               |
| ------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| Index with a boolean mask that is a frame-labeled array or a traced array | `where`, which keeps the shape, or a label expression when the condition is on the labels |
| Index with a boolean mask that has the full shape of the array            | `where`, or `unpivot` followed by an index with a NumPy mask, outside of `jax.jit`        |
| `nonzero`                                                                 | `where`, or `nonzero` on `array.values()` outside of `jax.jit`                            |
| `unique_values`, `unique_counts`, `unique_inverse`, `unique_all`          | The same function on `array.values()`                                                     |

An index array is an argument, so it can select labels. An integer or boolean index that
is a NumPy array is concrete during tracing, so the selected label rows are known. A
boolean index is converted to integer positions with `np.flatnonzero`. A JAX index array
is converted with `np.asarray` when it is concrete. A traced index array raises
`TypeError`, because the labels of the result would depend on it. This corrects D18.

`equals` and the scalar conversions return Python values, so they need concrete values.
Under `jax.jit`, they raise the JAX error for a traced array, as `bool` of a traced JAX
array does.

### Functions without labels

The following functions get no implementation, and the documentation must state the
alternative.

| Function                                                 | Reason                                                                                                     | Alternative                                                                                   |
| -------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| `reshape`                                                | A general reshape has no rule for the labels.                                                              | `pivot`, `unpivot`, `expand_dims`, `squeeze`                                                  |
| `repeat`, `tile`                                         | The result contains each label more than one time, so alignment is not possible.                           | `stack` or `concat` with new labels                                                           |
| `broadcast_to`                                           | The new entries of the axis need labels.                                                                   | A binary operation with an array that has the labels, or `broadcast_arrays`                   |
| `arange`, `linspace`, `eye`, `meshgrid`, `zeros`, `ones` | The result has no labels.                                                                                  | `from_values_and_labels`, the `*_like` functions                                              |
| `__setitem__` and the in-place operators                 | All arrays are immutable.                                                                                  | `where`                                                                                       |
| `sort`, `argsort`                                        | The order of the labels would depend on the values.                                                        | `sort_by_labels`, or an explicit index with `np.argsort(array.values())` outside of `jax.jit` |
| `searchsorted`                                           | The input is sorted by value, and the result has positions in that order. No action on the labels matches. | `np.searchsorted` on `array.values()`                                                         |
| `take_along_axis`                                        | Each lane selects other entries, so no label frame matches.                                                | `take` with one index for all lanes                                                           |
| Complex numbers in the lazy implementation               | The DataFrame backends have no complex data type.                                                          | Conversion to the eager implementation                                                        |

The array API allows a binary operation on arrays with a different number of dimensions.
polder keeps the current error, because an axis that is added without a statement from
the user can pair the wrong label frames. The user adds the axis with `None` in an
index.

### Label identity

Two arrays that come from the same source often contain the same label frame object.
`sin(array)` already returns an array with the label objects of its input. A binary
operation does not, because `_align_labels` returns `label_frames[0].select(columns)`,
which is a new object.

The decision is that each operation returns the label frame objects of its input when
the labels do not change, and that `align` compares objects with `is` before it compares
rows. This gives three levels of alignment cost.

1. Same object: no label work and no copy of the values.
2. Equal rows: one comparison per column, which took 1.5 ms for a million integer rows,
   and no copy of the values.
3. Different order: a join and a reorder of the values, as today.

Narwhals has no `DataFrame.equals`, so level 2 compares the columns one at a time with
Narwhals series. This took 1.5 ms against 0.7 ms for `pl.DataFrame.equals`, so native
code for each backend is not necessary.

A check whether the permutation from the join is the identity is not an alternative to
level 2. The check took 1.1 ms, which is about the same as the copy of 1.4 ms that it
avoids, and the join that computes the permutation runs before the check.

The rejected alternative is a cache of comparison results, with the identity of the
frames as the key. It needs weak references to objects that Narwhals creates again on
each `from_native` call, so the cache has few hits.

### Unique labels

Alignment and `pivot` assume that the rows of a label frame are unique. `concat`, `diff`
and an integer array index with a repeated position can create a repeated row. The check
`is_duplicated().any()` took 29 ms for 1 000 000 rows with one integer column, and 42 ms
with an integer and a string column. A left join of the same frames took 44 ms and 108
ms. A creation takes 1.6 µs, so a check at creation would make it cost as much as a
join.

The proposal is a check when a join or `pivot` needs it. Each `Labels` object stores the
state of each frame, which is "unique" or "unknown". A check that passes sets the state
to "unique", so it runs one time for each frame. A check that fails raises
`DuplicateLabelError`. A frame is immutable, so the state cannot become stale. The state
is not part of the equality or the hash of `Labels`, so it does not change the cache of
`jax.jit`.

An operation passes the state "unique" on in two cases. The result rows are a subset or
a permutation of the input rows, or they are unique by construction.

1. The elementwise functions and `where` return the input frame objects.
2. `flip`, `roll`, `sort_by_labels`, `permute_dims`, slices, filters and mappings keep a
   subset of the rows. An integer array index passes the state on when its positions
   have no repeat, which costs one sort of the positions.
3. Reductions return no frame for the removed axis. A reduction with `over` returns
   unique rows by construction.
4. `pivot` and `unpivot` return unique rows by construction.

An operation that can create a repeated row sets the state "unknown". These are
`concat`, `stack` with its `labels` argument, `diff`, `from_values_and_labels` and
`from_frame`. Levels 1 and 2 of the alignment need no check, because they do not join.

### Scalar operands

A Python scalar is passed to the backend operator without a conversion. The backend then
applies its own promotion rule, in which the scalar takes the data type of the array.
This corrects D1 and removes the temporary array. The result has the labels of the array
operand.

### Error types

A new module `polder/exceptions.py` defines the errors, so that user code can catch
them.

| Class                 | Base class   | Raised when                                                                               |
| --------------------- | ------------ | ----------------------------------------------------------------------------------------- |
| `LabelAlignmentError` | `ValueError` | Label frames have different columns or rows, or are not aligned while `auto_align` is off |
| `DuplicateLabelError` | `ValueError` | A label frame has a repeated row in a join                                                |
| `UnlabeledAxisError`  | `ValueError` | An operation needs labels on an unlabeled axis                                            |

Each class has a standard base class, so existing code that catches `ValueError` works.
The bare `Exception` and `KeyError` in `eager/align.py`, `lazy/align.py` and
`eager/array.py` are replaced.

## Cleanup

### Python version

The package requires Python 3.11, and CI tests Python 3.11, 3.12 and 3.13. Stage 0
changes `requires-python` to `>=3.12`, `.python-version` to 3.12, and the CI matrix to
3.12 and 3.13. There are two reasons.

1. `types-array-api` 1.3.0 requires Python 3.12. For Python 3.11, the lock file contains
   version 1.1.4. `polder/eager/value_array.py` therefore imports `array_api._2024_12`
   only under `TYPE_CHECKING`, and defines placeholder protocols otherwise.
2. Python 3.12 has the type parameter syntax of PEP 695 and the `type` statement. The
   package imports `typing_extensions` only for `TypeAliasType`, in
   `protocols/array.py`, `eager/pivot.py` and `eager/value_array.py`. The `type`
   statement replaces `TypeAliasType`, so the `typing-extensions` dependency is removed.

All generic classes and functions use the PEP 695 syntax, and the `TypeVar` definitions
at module level are removed. With PEP 695, the type checker infers the variance of a
type parameter.

### Type checker

`ty check` on `src` and `tests` reports 387 diagnostics.

| Rule                           | Count |
| ------------------------------ | ----- |
| `invalid-attribute-access`     | 216   |
| `not-callable`                 | 105   |
| `unused-type-ignore-comment`   | 36    |
| `incompatible-method-override` | 10    |
| `invalid-argument-type`        | 8     |
| `not-subscriptable`            | 3     |
| `invalid-explicit-return`      | 3     |
| `inconsistent-mro`             | 3     |
| `redundant-cast`               | 2     |
| `invalid-generic-class`        | 1     |

Of these, 276 diagnostics are in `tests/eager/test_binary.py`. Two changes in a copy of
the repository removed all diagnostics except 59.

1. The protocol declares `values` as `Descriptor[Self, ValuesIndexer[ValueArrayType]]`.
   ty does not resolve this descriptor, so each `array.values()` and `array.values[...]`
   gives an `invalid-attribute-access` or a `not-callable` diagnostic. A property that
   returns `ValuesIndexer[ValueArrayType]` supports both forms and has no diagnostic.
2. `AlignmentResults` in `eager/align.py` and `lazy/align.py`, and `ArrayAttributes` in
   `lazy/pivot.py`, have the bases `Generic` and `NamedTuple`, which gives an
   inconsistent MRO. The PEP 695 form
   `class AlignmentResults[FrameT: nw.DataFrame[Any]](NamedTuple)` works at runtime on
   Python 3.12, and ty reports no diagnostic.

The remaining diagnostics get the following corrections.

1. The constrained type variable `FrameT` of Narwhals does not accept the frame types of
   polder, which gives `invalid-argument-type`. polder uses its own type parameters with
   a bound.
2. `LabelFrameType` is covariant, and it is the type of an argument of
   `from_values_and_labels`, which gives `invalid-generic-class`. With PEP 695, ty
   infers the variance. A frozen dataclass of this form, with a `Protocol` base and a
   class method that returns `Self`, had no diagnostic.
3. The classes `NumpyArray` and `JaxArray` give most of the
   `incompatible-method-override` diagnostics. They are removed, see
   [Value array types](#value-array-types).
4. The `# type: ignore` comments and `cast` calls that ty reports as unused are removed.

ty is pinned to one version in the `dev` dependency group, because ty has no stable
release and a new version can add diagnostics. `pyproject.toml` gets a `[tool.ty]`
section with the Python version and the source paths. The CI workflow gets one step
`uv run ty check --error-on-warning src tests`, which fails on each diagnostic. The step
runs with Python 3.12 only, because the code has no part that depends on the Python
version.

### Value array types

`polder/eager/value_array.py` uses `Array` and `ArrayNamespace` from `types-array-api`.
The overloads of `from_values_and_labels` select between `NumpyArray` and `JaxArray`,
which are subclasses of `np.ndarray` or the JAX array and of `Array`. These classes
exist only for the type checker. A general overload with `Array[Any, Any]` is not
possible, because NumPy, JAX and `array-api-strict` arrays do not satisfy that protocol
under ty.

The proposal is a small protocol in `polder/protocols/value_array.py` with only the
members that polder uses. NumPy, JAX and `array-api-strict` arrays satisfy this protocol
under ty.

```python
class ValueArray(Protocol):
    @property
    def shape(self) -> tuple[int | None, ...]: ...
    @property
    def ndim(self) -> int: ...
    @property
    def dtype(self) -> Any: ...
    def __array_namespace__(self, /, *, api_version: Any = None) -> Any: ...
    def __getitem__(self, key: Any, /) -> Self: ...
    def __add__(self, other: Any, /) -> Any: ...
```

`api_version` has the type `Any`, because NumPy declares the argument with a `Literal`
type, and NumPy arrays do not satisfy a protocol with `str | None`. The other operators
are added in the same form.

`EagerFrameLabeledArray` gets a type parameter with the bound `ValueArray`, and
`from_values_and_labels` gets one signature for all arrays.

```python
def from_values_and_labels[ArrayT: ValueArray](
    values: ArrayT, labels: Sequence[LabelFrame | None], ...
) -> EagerFrameLabeledArray[ArrayT]: ...
```

A function of this form returned the type `ndarray` for a NumPy argument and `Array` for
a JAX argument under ty. The overloads, `NumpyArray`, `JaxArray` and the runtime
dependency on `types-array-api` are removed.

The protocol gives no types to the namespace functions, because `__array_namespace__`
returns `Any`. A second protocol `ValueNamespace[ArrayT]` declares the namespace
functions that polder calls, such as `take`, `concat` and `where`, with `ArrayT` as the
type of the arrays. A function `namespace_of(values: ArrayT) -> ValueNamespace[ArrayT]`
calls `array_api_compat.array_namespace` and contains the only `cast` of the package.
Each stage adds the namespace functions that it uses. ty does not check the `cast`, so
only the tests find a namespace function whose signature differs from the protocol.

### Stage 0: cleanup

1. Change the Python version, the CI matrix and the lock file to Python 3.12.
2. Change all generics and type aliases to the PEP 695 syntax, and remove
   `typing-extensions`.
3. Add `ValueArray`, `ValueNamespace` and `namespace_of`, and give
   `from_values_and_labels` one generic signature. Remove `NumpyArray`, `JaxArray` and
   the `types-array-api` dependency.
4. Change `values` to a property and correct the remaining diagnostics.
5. Add ty to the `dev` dependency group, and add the ty step to CI.

**Tests.** The existing tests must pass without a change to their logic. A new directory
`tests/typing` contains files with `assert_type` calls for the public functions, such as
the type of `from_values_and_labels` for a NumPy and a JAX array, and the type of
`array.values()`. ty checks these files in CI. pytest also runs them, so that each file
is valid at runtime. Each later stage adds `assert_type` calls for its functions.

## Test strategy

The test suite has 407 passing and 55 skipped tests, which run in 9.2 s. The eager tests
compare with NumPy on the bare values. The tests in `tests/operations` run on both
implementations through the `implementation` fixture. `value_array_type` selects NumPy
or JAX, and `shuffle_labels` returns the same labels in another order. The plan adds
about 100 functions, so a test file with separate cases for each function does not
scale. The additions below keep the coverage complete with less code per function.

### Case table

A module `tests/operations/cases.py` contains one entry for each public function. An
entry has the function, the shapes and label columns of the inputs, the arguments, the
NumPy reference function, and the expected label rule. Shared test functions run each
entry of the table.

1. The reference test compares the values with the NumPy reference on the bare values,
   for each `value_array_type`. It compares the labels with the label rule.
2. The shuffle test calls the function with inputs from `shuffle_labels`. The result
   must be equal to the reference result after alignment.
3. The `jax.jit` test calls the function under `jax.jit` and compares the result with
   the result without `jax.jit`. A second call with new arrays with equal labels must
   not trace the function again, which a counter in the traced function shows.
4. The label independence test calls the function with two inputs that have equal labels
   and different values. The labels of the two results must be equal. This tests rule 2
   of [Label actions](#label-actions).
5. The lazy test compares the lazy result with the eager result, as in
   [Lazy test method](#lazy-test-method).
6. The deferred test compares the deferred result with the eager result, from stage 13.

The inputs of each entry include a zero-dimensional array when the function accepts one,
an axis of size 0, and an unlabeled axis of size 1. A label rule that is correct for
other shapes can fail for these shapes.

A completeness test compares the table with `polder.__all__`. Each public function must
have an entry, or a place in an exclusion list with a reason. The `jax.jit` test has no
exclusion list, because of the rule in
[Shapes that depend on values](#shapes-that-depend-on-values). `equals` and the scalar
conversions have a separate test, which checks that they raise the JAX error under
`jax.jit`. The lazy exclusion list replaces `_LAZY_UNSUPPORTED`. At the end of stage 10,
it contains only the functions from
[Functions without labels](#functions-without-labels).

### Property tests

Hypothesis is added to the `dev` dependency group. Its strategies generate label frames
with unique rows, with integer and string columns, and value arrays of the matching
shape. The tests check six properties.

1. An elementwise function returns the same result after alignment when the labels of an
   operand are shuffled.
2. `unpivot` after `pivot` returns the input array, for each selection of pivot columns.
3. `concat` followed by slices at the input sizes returns the input arrays.
4. `permute_dims` followed by the inverse permutation returns the input array.
5. A reduction with `keepdims=True` broadcasts in a binary operation with its input.
6. `diff` returns the same labeled array when the stored order of the input is shuffled.
   `cumulative_sum` and `cumulative_prod` do the same after `sort_by_labels`.

A Hypothesis profile for CI limits the number of examples per test.

### Error and regression tests

Each error class from [Error types](#error-types) gets a test for each place that raises
it. Each defect from D1 to D21 gets a regression test, with the defect identifier in the
test name.

### Structural tests

A test for a cost property counts operations, and does not measure time. A time limit
gives random failures on a shared CI machine. A fixture patches a function, such as the
join of the frame type, and counts its calls. Examples:

1. `x + x`, and `x + y` with equal labels, run no join. An operand with shuffled labels
   runs one join per axis.
2. A chain of `jax.jit` calls compares no label frames with a join.
3. The lazy `values()` collects the value frame one time.
4. A deferred chain collects one time for each call of `values()`.
5. Under `jax.jit`, a chain of index operations on an `IndexedArray` gives one gather
   per leaf in the jaxpr.
6. A chain of operations that keep the labels unique runs the uniqueness check at most
   one time. The case table states the expected state for each function.

### Backend matrix

The `frame_backend` fixture from [Lazy test method](#lazy-test-method) also runs the
eager case table with Polars, pandas and PyArrow label frames, because the eager label
operations also use Narwhals.

### Documentation tests

pytest-markdown-docs runs the code blocks of the documentation pages. Each stage adds
examples to the user guide, so these examples are tested as well.

## Eager implementation

Each stage is one or a few pull requests. Each stage also updates the user guide and the
table in `docs/api/operations.md`.

### Eager test method

Each new function gets a test against the same NumPy function on the bare values. The
`value_array_type` fixture in `tests/conftest.py` runs the test for NumPy, JAX and
`array-api-strict`. The test also compares the labels of the result with an expected
tuple of frames.

Each function with a label rule gets a test with shuffled labels from `shuffle_labels`,
to show that the rule holds after alignment. Each function also gets a test under
`jax.jit`. The [case table](#case-table) runs these tests.

### Stage 1: defects and backend independence

This stage contains no new functions. It comes first because each later stage builds on
the index helper, the alignment and the dispatch.

**Index helper.** A new function `index_axis(xp, values, axis, index)` in
`polder/eager/value_array.py` replaces each expression of the form
`values[(slice(None),) * axis + (index,)]`. It corrects D6.

```python
def index_axis(xp, values, axis, index):
    """Index `values` along one axis and keep all other axes."""
    if is_integer_array(index):
        # `take` is the array API function for an integer array index.
        return xp.take(values, index, axis=axis)
    # A trailing `...` makes the index valid for each number of dimensions.
    return values[(slice(None),) * axis + (index, ...)]
```

`pivot` flattens its two-dimensional index array, calls `xp.take`, and reshapes the
result with `xp.reshape`.

**`__getitem__`.** The loop over the indices first expands `...` to the number of
`slice(None)` entries that fills the remaining axes. A boolean mask must be a NumPy
array or a concrete JAX array. It is converted to integer positions with
`np.flatnonzero`, and then handled as an integer array. A JAX index array is converted
with `np.asarray`, and a traced index array raises `TypeError`. See
[Shapes that depend on values](#shapes-that-depend-on-values). This corrects D2 and D18.

When the positions from an expression, a mapping or a mask form a contiguous range, the
values are indexed with a slice. See [P1](#p1-positions-of-a-filter-as-a-slice).

**Alignment.** `align` gets the three cost levels from
[Label identity](#label-identity). This corrects D7 and D8. The join of level 3 adds a
row index to both frames, and the permutation is placed with a scatter,
`positions[left_index] = right_index`, so the result does not depend on the row order of
the join. This corrects D17.

```python
def labels_are_equal(left, right) -> bool:
    """Compare two label frames per column, with null equal to null."""
    if left is right:
        return True
    if left.columns != right.columns or len(left) != len(right):
        return False
    for column in left.columns:
        x, y = left[column], right[column]
        # A comparison with null returns null, so null counts as not equal.
        same = ((x == y) | (x.is_null() & y.is_null())).fill_null(False)
        if not same.all():
            return False
    return True
```

`_align_labels` calls `labels_are_equal` for each frame against the first frame. When
all frames are equal, it returns the original frame objects and `slice(None)` for each
array, and `align` does not index the values. Only a frame that is not equal goes
through the join. `_check_label_alignment` uses the same function, so a check never
costs more than an alignment. `narwhals_df_equals` is removed, and `Labels.__eq__` and
`equals` use `labels_are_equal`. A chain of jitted calls then compares the frames with
`is` only, which corrects D19. See
[Label comparison under JIT compilation](#label-comparison-under-jit-compilation).

Columns in a different order are equal labels in the join path today. `labels_are_equal`
therefore compares after a `select` in the column order of the first frame when the
column sets are equal.

**Binary operators.** `_perform_binop` passes a scalar to the operator directly and
returns `NotImplemented` for an unknown operand type. A NumPy scalar of each type is a
scalar operand. This corrects D1, D4 and D20.

**NumPy protocols.** A mixin class `NumpyProtocolMixin` in
`polder/numpy_protocol/mixin.py` defines `__array_ufunc__ = None` and an `__array__`
method that raises `TypeError` with the message to use `values()`. Both array classes
inherit it. NumPy then raises an error and does not return an object array. This
corrects D21. Stage 14 replaces `__array_ufunc__ = None`.

**Matrix product.** `matmul` follows the array API rules for the shapes. The last axis
of the left operand is aligned with the second to last axis of the right operand, or
with its only axis. The stack axes are aligned as in a binary operation. `__rmatmul__`
is added. This corrects D3.

**Creation.** `from_values_and_labels` accepts each array for which
`array_api_compat.is_array_api_obj` returns `True`. Its type is the generic signature
from [Value array types](#value-array-types). This corrects D5.

**`from_frame`.** The eager function gets an argument `array_namespace`, with NumPy as
the default. It converts the value column with `to_numpy` and then with
`array_namespace.asarray`.

**Other items.**

1. Add `array-api-strict` to the `dev` dependency group and to the `value_array_type`
   fixture.
2. Add `polder/exceptions.py` and replace the bare exceptions, which corrects D9.
3. Export `align` from the `polder` package, which corrects D10.
4. Change `polder/operations/unary.py` and `polder/operations/align.py` to
   `singledispatch` functions.
5. Add the `benchmarks` directory with the cases for the existing operations. See
   [Scaling benchmarks](#scaling-benchmarks).

**Tests.** Add the case table with entries for the existing functions, the completeness
test, the regression tests for D1 to D10 and D17 to D21, and the structural tests for
the three levels of alignment. D17 gets a test with a patched join that returns its rows
in reverse order. D18 gets a test with a concrete JAX index and a test with a traced
index. `array-api-strict` in `value_array_type` runs all existing eager tests, which is
the test for D6.

### Stage 2: accessors and conversions

1. Add `dtype()` and `size()` as methods, and `ndim` and `device` as properties, to the
   protocol and to both implementations.
2. Add `T` as a property that reverses the axes of an array with two dimensions. Add
   `mT` as a property that swaps the last two axes.
3. Add `astype`, `to_device`, and the scalar conversions `__bool__`, `__int__`,
   `__float__`, `__complex__` and `__index__`.
4. Add `zeros_like`, `ones_like`, `full_like` and `empty_like`.

`ndim` is a property. The eager implementation reads it from the label tuple, and the
lazy implementation reads a stored integer. Neither reads the values. `device` is a
property, because the eager implementation returns `array_api_compat.device(values)`,
which does not compute. Under `jax.jit`, this function returns `None` for a traced
array, so `device` returns `None` there. The lazy implementation returns `"cpu"`,
because `values()` returns a NumPy array.

`shape()` and `size()` are methods, because the lazy implementation collects the shape
frame. `dtype()` is a method, because the lazy implementation reads the schema of the
value frame. `T` and `mT` are properties, because `array.T` is the form that each NumPy
user knows.

The lazy implementation gets the accessors and the scalar conversions in this stage as
well, because they are part of the protocol. `dtype()` reads `collect_schema()` of the
value frame and converts the Narwhals data type to a NumPy data type with a table in
`polder/lazy/dtypes.py`.

**Tests.** Case table entries for each function. The scalar conversions get the test
that they raise under `jax.jit`, and a test that they raise `TypeError` for an array
with more than zero dimensions. The lazy accessors get a structural test that `ndim`,
`device` and `dtype()` do not collect. `ndim` and `device` get a test under `jax.jit`.

### Stage 3: elementwise functions

1. Add the function form of each binary operator, such as `add`, `multiply`, `equal` and
   `bitwise_and`. Each one is the existing function from `eager/binary.py` under the
   array API name.
2. Add the binary functions without an operator: `atan2`, `hypot`, `copysign`,
   `logaddexp`, `maximum`, `minimum`, `nextafter`, `logical_and`, `logical_or` and
   `logical_xor`. `_generate_binop` gets the same form as `_generate_unop`, with a
   function that selects the operation from the array namespace.
3. Add `clip` and `where`. A new helper `align_operands(*operands)` aligns up to three
   arrays and passes scalars through, and `_perform_binop` uses it as well.
4. Add `map_elementwise(function, *arrays, check=False)`. It aligns the arrays as a
   binary operation does, and it calls `function` one time with the aligned value
   arrays. The function does not run for each entry. It must return an array of the same
   shape. Each entry of the result must depend only on the entries of the inputs at the
   same position. The result has the labels of the aligned arrays. With `check=True`,
   the eager implementation outside of `jax.jit` also calls `function` on the values in
   reverse order along each axis. It raises `ValueError` when the result is not the
   reversed result of the first call.

polder cannot check that a function is elementwise, see [Label actions](#label-actions).
The probe of `check=True` was tested on a one-dimensional array. It passed `np.sin` and
`np.negative`, and it found `np.sort` and `np.cumsum`. It does not find a function that
is symmetric under the reversal, such as `v + v.sum()`. The name and the documentation
state the contract for all other cases.

`map_elementwise` has no lazy implementation, see
[Missing expressions](#missing-expressions). The function is the way to apply a function
that polder does not wrap, such as one from `jax.scipy.special`. This keeps the number
of wrapped functions limited to the array API, which is the scope that the README
states.

**Tests.** Case table entries for each function. The data type of each binary function
with a Python scalar is compared with NumPy for each integer and floating point type,
which is the test for D1. `where` gets a test with three operands that each have another
label order. `map_elementwise` gets a test with a function that changes the shape, which
must raise an error. A test with `check=True` for `np.sort` must raise `ValueError`.

### Stage 4: reductions

One generator creates all reductions, in the same way as `_generate_unop`.

```python
def _generate_reduction(op_generator):
    def _perform_reduction(array, /, *, axis=None, keepdims=False):
        axes = normalize_axes(axis, array.ndim)
        values = op_generator(array.array_namespace)(
            array._values, axis=axes, keepdims=keepdims
        )
        labels = tuple(
            None if i in axes else axis_labels
            for i, axis_labels in enumerate(array._labels)
            if keepdims or i not in axes
        )
        return array.from_values_and_labels(values, labels)
    return _perform_reduction
```

1. Add `sum`, `prod`, `mean`, `min`, `max`, `std`, `var`, `all`, `any` and
   `count_nonzero`. The extra arguments of the array API, `dtype` and `correction`, are
   passed to the backend function.
2. Add `argmin` and `argmax`, which accept one axis.
3. Add `cumulative_sum` and `cumulative_prod`, which keep the labels and accumulate in
   the stored order. The user calls `sort_by_labels` first when the order must follow
   the labels.
4. `axis=None` returns a zero-dimensional array with an empty label tuple.
   `EagerFrameLabeledArray` already accepts this shape.
5. Add the argument `over` to all reductions except `argmin` and `argmax`, see
   [Reductions over labels](#reductions-over-labels). The group codes come from the
   DataFrame backend. Add `scatter_reduce` with the NumPy and JAX scatters and the
   padded form.

**Tests.** Case table entries for each reduction with an integer axis, a negative axis,
a tuple of axes, `axis=None` and `keepdims=True`. Reductions over an axis of size 0 and
over values with NaN are compared with NumPy. The property test for `keepdims` from
[Property tests](#property-tests) starts in this stage. `cumulative_sum` after
`sort_by_labels` gets a test with shuffled labels, which must give the same labeled
array. A reduction with `over` is compared with the `pivot` of the columns followed by
the reduction. The test uses groups of equal size, groups of other sizes and `jax.jit`.
`argmin` with `over` and an input with both `axis` and `over` raise `ValueError`. The
padded form gets the same tests with `array-api-strict` values. A skewed group raises
`ValueError` above the limit in the padded form.

### Stage 5: axis manipulation

1. Add `permute_dims`, `moveaxis` and `matrix_transpose`. Each one applies the same
   permutation to the value axes and to the label tuple.
2. Add `expand_dims` and `squeeze`. `expand_dims` is equal to an index with `None`.
   `squeeze` raises `ValueError` for a labeled axis, also when its size is 1, because
   the label row would be lost. The user removes such an axis with an integer index.
3. Add `flip`, `roll` and `take`. Each one computes the integer positions per axis one
   time, and applies them to the label frame with `frame[positions, :]` and to the
   values with `index_axis`. The `indices` argument of `take` must be a NumPy array or a
   concrete JAX array, as for an integer array index.
4. Add `sort_by_labels`, which computes the positions by a sort of the label frame and
   applies them as in item 3.
5. Add `concat`. It aligns all axes except the concatenation axis, concatenates the
   label frames of that axis with `nw.concat`, and raises `LabelAlignmentError` when
   their columns differ.
6. Add `stack`, with a required `labels` argument that contains one row per input array,
   and `unstack`, which returns a tuple of arrays without that axis.
7. Add `broadcast_arrays`, which is `align` followed by a broadcast of the unlabeled
   axes. A broadcast axis gets the label frame of the array that has labels on it.
8. Add the check for unique labels, with the stored state from
   [Unique labels](#unique-labels), to the join path of `align` and to `pivot`.
9. Change `pivot` and `unpivot` to the methods from
   [P2](#p2-pivot-with-codes-and-a-scatter) and [P3](#p3-unpivot-with-repeat-and-tile).

**Tests.** Case table entries for each function. The property tests for `concat`,
`permute_dims` and the `pivot` round trip start in this stage. `squeeze` of a labeled
axis and a repeated label row in `align` and `pivot` get error tests. `sort_by_labels`
gets a test that its result is equal to its input after alignment, and a test that a tie
keeps the stored order.

### Stage 6: shape changes

1. Add `diff(array, /, *, axis=-1, n=1)`. The positions come from the sort of the label
   frame by all its columns. The values come from `xp.diff` on the sorted values, and
   each label column is diffed in the same way. See [Shape changes](#shape-changes).

**Tests.** Case table entries for `diff`. A date column, an integer column and a frame
with two columns give the expected labels and values. `n=2` gets a test against the
NumPy second difference of the sorted values. A string column raises `TypeError`, and an
unlabeled axis raises `UnlabeledAxisError`. The shuffle test and the property test for
the stored order apply to `diff`.

### Stage 7: linear algebra

1. Add `tensordot`. The `axes` argument selects the axis pairs, and `align` already
   accepts these pairs in its `axes` argument. The result has the remaining label frames
   of the left operand, followed by the remaining label frames of the right operand.
2. Add `vecdot`, which contracts one axis after a full alignment.
3. Leave the `linalg` and `fft` extensions of the array API out. `map_elementwise`
   applies a function that keeps the shape to the values. A function such as
   `linalg.inv` has a clear label rule, so it can be added later on request.

**Tests.** Case table entries for `matmul`, `tensordot` and `vecdot`, with stacked
operands and with shuffled labels on the contracted axes.

## Lazy implementation

### Lazy test method

Each function has one shared test in `tests/operations` that runs on both
implementations through the existing `implementation` fixture. For the lazy
implementation, the test converts the result with `convert` and compares it to the eager
result with `equals`. The eager implementation is therefore the reference, and the eager
tests against NumPy are the base of that reference.

The tests run with `use_eager_evaluation_for_lazy_arrays` on and off. A new fixture
`frame_backend` runs the lazy tests with Polars, pandas and PyArrow label frames, and
with DuckDB as the lazy engine after stage 8. `_LAZY_UNSUPPORTED` in
`tests/operations/test_unary.py` becomes the lazy exclusion list of the
[case table](#case-table), so that the missing functions are visible in one place.

### Stage 8: internal structure

This stage changes the fields of `LazyFrameLabeledArray` before the number of operations
grows. Each later operation then uses the final structure.

**Constructor.** Each operation calls
`type(arr)(labels, values, shape, n_dims, frame_ns)` with all fields. A new field then
needs a change in each operation. The class gets a method `_replace(**changes)` that is
based on `dataclasses.replace`, and all operations use it.

**Index data type.** All index columns, the `axis` column and the `size` column get one
fixed data type, `nw.Int64`. Each place that creates such a column casts it:
`_create_index_df`, each `with_row_index` call, and `upcast_scalar`. This corrects D14.
A signed type is necessary because several plans subtract from an index.

**Deferred checks.** A new field `_checks` holds the conditions that depend on data. See
[Deferred validation](#deferred-validation). `align` adds a check that the label rows
match, which corrects D12. With `auto_align` off, `align` adds a check that the order is
equal and does not reorder, which corrects D11.

**Zero-dimensional arrays.** The value frame has one row and no index column, and the
shape frame has no rows. `_create_index_df` returns a frame with one row and a
placeholder column in that case, because a Polars frame without columns has no rows.
This corrects D13 and is necessary for `axis=None` in the reductions.

**Data types.** After each operation, the `value` column is cast to the data type that
the eager implementation returns. See [Data types](#data-types). A scalar operand is
added with `nw.lit(scalar, dtype)` in the data type of the array, and not as a second
array with a cross join. This corrects D15 and removes one join per scalar operation.

**Label identity.** `align` skips the joins for an axis when the label frames are the
same objects. This is level 1 from [Label identity](#label-identity). Level 2 is not
available, because a comparison of lazy frames needs a collect.

**Lazy engine.** `from_values_and_labels`, `from_frame` and `convert` get an argument
`lazy_backend`. The frames are created with the backend of the label frames and then
converted with `frame.lazy(backend=lazy_backend)`. This corrects D16. `labels()` already
collects with `collect(backend=self._frame_ns)`, so the user gets label frames of the
original type.

**Values index.** `values[...]` filters the value frame on the selected index positions
before the collect.

**Collect.** `values()` uses the scatter from [P4](#p4-lazy-values-with-a-scatter), and
`collect()` collects all frames together, as in [P5](#p5-one-collect-for-all-frames).

**Tests.** Regression tests for D11 to D16. Structural tests check that `values()`
collects one time, and that `align` with the same label objects adds no join. Each
deferred check gets a test that its error message is raised by `values()`.

### Stage 9: protocol parity

**`__getitem__`.** The method handles one axis at a time, like the eager method. Each
index type creates a new label frame for the axis, and a mapping from the old position
to the new position.

| Index         | New label frame                                                     | Values                                                                        |
| ------------- | ------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| Integer       | Axis removed                                                        | Filter on the position, drop the index column, rename the later index columns |
| Slice         | Filter on the position range, new row index                         | Inner join with the mapping                                                   |
| Integer array | Join with a frame of the positions, which is created from the array | Inner join with the mapping                                                   |
| Mapping       | Filter on the column values. Axis removed when no column remains.   | As an integer or as a slice                                                   |
| Expression    | `filter(expression)`, new row index                                 | Inner join with the mapping                                                   |
| Boolean array | Converted to integer positions, then as an integer array            | As an integer array                                                           |
| `None`        | New unlabeled axis                                                  | New index column with the value 0, rename the later index columns             |

See [Index operations](#index-operations) for the details.
`tests/eager/test_indexing.py` moves to `tests/operations` and runs on both
implementations.

**`equals`.** The method returns `False` without a collect when the number of dimensions
or the label columns differ. Otherwise it builds one plan that counts the label rows and
value rows that differ, with the join method of `align`, and collects one number. NaN
values are equal to NaN values, as in the eager method.

**`__matmul__`.** The plan was tested against NumPy.

```python
left.join(right, left_on="__index1", right_on="__index0_right")
    .group_by("__index0", "__index1_right")
    .agg((nw.col("value") * nw.col("value_right")).sum().alias("value"))
```

The contracted axes are aligned first with `align(left, right, axes=((-1, 0),))`, which
already exists.

**Unary functions.** The 17 missing functions are added with the methods from
[Missing expressions](#missing-expressions).

**Tests.** The moved index tests and the case table entries for `equals`, `__matmul__`
and the unary functions run on both implementations. `equals` gets a structural test
that it collects one time.

### Stage 10: function parity

The stages 3 to 7 are repeated for the lazy implementation, in the same order. Most
functions follow one of four patterns, and each pattern gets one generator function.

| Pattern                 | Functions                                                            | Lazy plan                                                                                                                                                                                    |
| ----------------------- | -------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Expression on `value`   | Elementwise functions, `astype`, `clip`, `where`                     | `with_columns` on the value frame, after a join for more than one array                                                                                                                      |
| Change of index columns | `permute_dims`, `moveaxis`, `expand_dims`, `squeeze`, `flip`, `roll` | `rename` or an expression on the `__index` columns and the shape frame                                                                                                                       |
| Aggregation             | Reductions, `matmul`, `tensordot`, `vecdot`                          | `group_by` on the index columns that stay, then an aggregation                                                                                                                               |
| Window                  | `cumulative_sum`, `cumulative_prod`, `diff`                          | An expression with `over` on the other index columns and `order_by` on the index column of the axis. For `diff`, the index column is the rank of the rows in the order of the label columns. |

The second pattern has no cost that depends on the number of entries. `permute_dims` is
one `rename` on the value frame, a permutation of the label tuple, and a new `axis`
column in the shape frame.

`concat` adds an offset to the index column of each array after the first. The offset is
the sum of the sizes of the earlier arrays, which comes from their shape frames with a
cross join. The label frames get the same offset, and all frames are combined with
`nw.concat`.

`sort_by_labels` and `diff` use the rank from
[Order in a lazy frame](#order-in-a-lazy-frame). The rank of `sort_by_labels` replaces
the old index in the value frame and in the label frame.

**Tests.** The lazy exclusion list of the case table becomes shorter with each function.
The data type table from [Data types](#data-types) becomes a test that compares the lazy
result type with the eager result type for each function.

### Stage 11: backends

1. Add DuckDB to the `dev` dependency group and to the `frame_backend` fixture. Correct
   the differences from [Backend coverage](#backend-coverage).

**Tests.** The full case table runs with each value of `frame_backend`.

## Lazy implementation difficulties

### Deferred validation

A lazy operation cannot raise an error for a condition that depends on data, such as
labels that do not match. The shape frame currently has this role: an invalid operation
creates a missing or repeated row, and `shape` then raises "Array has invalid shape".
This message does not name the operation, and some conditions have no effect on the
shape frame, as D12 shows.

The suggested solution is a new field `_checks`, which is a tuple of lazy frames. Each
frame has one row and the columns `message` and `passed`. An operation that can fail
appends one frame. A helper builds the frame from a lazy frame and an aggregation
expression.

```python
def deferred_check(frame, passed: nw.Expr, message: str):
    return frame.select(nw.lit(message).alias("message"), passed.alias("passed"))

# In `align`: each label row of the other array must exist in the reference labels.
check = deferred_check(
    other_labels.join(reference_labels, on=label_columns, how="anti"),
    nw.len() == 0,
    f"Cannot align axis {axis}, because the labels have different rows.",
)
```

`values`, `shape`, `labels`, `equals` and `collect` evaluate
`nw.concat(checks).filter(~nw.col("passed"))` and raise the first message. This plan was
tested with Polars, where it returned the message for labels with different rows.
`collect` stores the result with an empty tuple, so each check runs one time. The result
of an operation contains the checks of all its operands.

The conditions that need a check are:

1. The labels of two arrays contain the same rows. This is the alignment check.
2. The labels of two arrays are in the same order, when `config.auto_align` is `False`.
3. An index with a mapping, such as `{"year": 2021}`, matches exactly one label row when
   it removes the axis.
4. An integer index is within the size of its axis.
5. The label rows are unique, for `align` and `pivot`.
6. The value frame has one row for each index combination. This replaces the null test
   in `values`.

A condition that does not depend on data is still raised when the operation is called.
Examples are a difference in the number of dimensions and a difference in the label
columns, which `collect_schema` returns without a collect.

The rejected alternative is a collect of the label frames in each operation, which gives
an immediate error. The label frames are small compared to the values, but the collect
then runs for each operation in a chain, and a SQL backend sends one query per
operation.

### Index operations

1. An integer, a slice or an integer array with a negative position needs the size of
   the axis. A call to `shape()` collects the shape frame. A cross join with the one-row
   size of the axis keeps the plan lazy. This was tested for the slice `[-2:3]` with
   `nw.when(bound < 0).then(nw.col("size") + bound)`.
2. An index that removes or reorders entries must renumber the `__index` column to the
   range from 0 to the new size. The lazy `pivot` already does this with
   `with_row_index(order_by=...)` on the filtered label frame. The value frame then gets
   the new index with an inner join on the old index. The inner join also removes the
   entries that the index does not select.
3. An integer array index is converted to a frame with the columns `__index` and
   `__new_index` before the plan is built, because the index array is eager data. A
   repeated position creates a repeated label row, which the check for unique labels
   reports in a later alignment.
4. An expression index filters the label frame. This is simpler than in the eager JAX
   case, because the long format has no fixed shape.
5. The number of dimensions after an index is known without a collect, because it only
   depends on the index types and the label columns.
6. A slice with a step is a filter on `(index - start) % step == 0`. A negative step
   also reverses the order in `with_row_index`.
7. The new size of the axis is a count of the new label frame. An unlabeled axis has
   size 1 and only accepts `:`, `0` and `None`, as in the eager implementation.

### Operations that change the shape

`diff` along axis `k` needs the rank of each label row in the order of all its label
columns. `with_row_index("rank", order_by=label_columns)` on the label frame gives it,
and a join on the old index moves it to the value frame. The expression
`nw.col("value").diff().over(other_index_columns, order_by="rank")` was tested, and the
same form gives the difference of each label column. The plan then removes the rows
where the rank is 0 and subtracts 1 from the rank in the value frame and the label
frame. It subtracts 1 from the size in the shape frame.

The new shape follows from the old shape with a fixed rule, so no data is needed. The
same holds for `concat`, `stack`, `expand_dims` and `squeeze`. A shape that depends on
labels, as for an index with a label expression, is a count of the new label frame. This
is the method of the lazy `pivot`. No shape depends on values, see
[Shapes that depend on values](#shapes-that-depend-on-values).

The design of the shape frame makes this possible. The shape is a lazy frame and not a
tuple of integers, so an operation can state the new size as an expression on the old
size.

### Order in a lazy frame

A Narwhals `LazyFrame` has no row order. `with_row_index` requires `order_by`, `unique`
has no `maintain_order` argument, and an order-dependent expression such as
`map_batches` raises an error. Each window operation must therefore name its order with
`over(..., order_by=...)`. `cum_sum` and `diff` were tested in this form with Polars and
with DuckDB.

`with_row_index("rank", order_by=columns)` on a label frame gives the position of each
row in the order of the label columns. `diff` and `sort_by_labels` use this rank. The
rank has no ties, because the rows of a label frame are unique. `cumulative_sum` and
`cumulative_prod` use the index column of the axis as `order_by`, which is the stored
order.

### Missing expressions

Narwhals has no expression for `tan`, the inverse trigonometric functions, the
hyperbolic functions, `log1p`, `sign`, `trunc`, `isinf`, `atan2`, `hypot`, `copysign`,
`nextafter`, and `prod` as an aggregation. Bitwise `xor` and the shifts are also
missing. The current code replaces a shift with a multiplication or division by a power
of 2, which has a different overflow behavior. There are three solutions, in order of
preference.

1. Derive the function from existing expressions when the result has the same accuracy.
   Examples are `tan` as `sin / cos`, `sign` and `trunc` with `nw.when`, `isinf` as not
   finite and not NaN, and `hypot` as `sqrt(x**2 + y**2)` with a scale factor against
   overflow.
2. Add native expressions per backend in a package `polder/lazy/native/`. The package
   has one module per backend, such as `polars.py` and `duckdb.py`. A module defines one
   function for each missing expression, with the name of the expression method that
   Narwhals would have. The function takes a native expression and returns a native
   expression. It does not refer to polder types, so it can move into the Narwhals
   module of the backend. The operation converts the frame with `to_native`, applies the
   function to the `value` column, and wraps the result with `from_native`. A lookup in
   the table of `frame.implementation` imports the module of the backend with
   `importlib` on the first use. The import of polder therefore loads no backend. This
   was tested for `arctan` with Polars and for `atan` with DuckDB. A backend without an
   entry raises `NotImplementedError` with the name of the backend. A function that is
   very inefficient or hard to write in a backend stays unsupported there, and the
   documentation lists the unsupported functions per backend.
3. Propose the missing expressions to Narwhals, and remove the table entries when a
   release contains them.

The functions from solution 2 are necessary for the inverse trigonometric functions,
`atan2`, `log1p`, `expm1` and `prod`. `log1p` and `expm1` have derived forms,
`log(1 + x)` and `exp(x) - 1`, but these lose accuracy for small values. The existing
lazy `expm1` therefore does not have the accuracy of the eager `expm1`. `nextafter`
stays unsupported.

Solution 2 adds backend code to a package that otherwise only uses Narwhals. The
alternative is a function that is missing for all backends, which conflicts with G3. The
package limits the backend code to one place, and each entry is one expression.

A call to a Python function on the values inside the plan is not possible, as
`map_batches` is not allowed on a lazy frame. `map_elementwise` therefore has no lazy
implementation, and the user converts the array with `convert`.

### Data types

The eager implementation returns the data type of its array backend, and the DataFrame
backends follow other rules. The following results were measured.

| Expression                     | NumPy  | Polars   | DuckDB     |
| ------------------------------ | ------ | -------- | ---------- |
| `max` of `[1.0, nan]`          | `nan`  | `1.0`    | `nan`      |
| `-7 // 2`                      | `-4`   | `-4`     | `-3`       |
| `-7 % 2`                       | `1`    | `1`      | `-1`       |
| `int8` `100 + 100`             | `-56`  | `-56`    | Error      |
| `int8` array plus `1`          | `int8` | `int64`  | Not tested |
| `bool` array plus `bool` array | `bool` | `uint32` | Not tested |

The suggested solution has four parts.

1. A function `result_dtype(operation, *dtypes)` in `polder/lazy/dtypes.py` returns the
   data type of the result. It converts the Narwhals data types to NumPy data types and
   calls `np.result_type`, with exceptions for true division and comparisons. The
   `value` column is cast to this type after each operation.
2. Floor division and remainder are written with expressions that have one definition on
   each backend: `floor(a / b)` for floating point values, and a correction with
   `nw.when` on the sign of the remainder for integers.
3. NaN propagation is made explicit in `min`, `max`, `argmin` and `argmax`, with an
   `is_nan().any()` aggregation and `nw.when`. This plan was tested and returned `nan`
   for a lane with a NaN.
4. Null and NaN stay separate. A null in the `value` column always means that an entry
   is missing. An operation that creates nulls, such as `diff`, must remove those rows
   in the same step.

Integer overflow stays a documented difference. An array backend wraps the value, DuckDB
raises an error, and a plan that copies the wrap behavior costs more than the operation.

### Reductions

A reduction is a `group_by` on the index columns that stay, followed by a rename of the
later index columns. With `keepdims=True`, the reduced index column is added again with
the value 0. Three cases need extra work.

1. A reduction over an axis of size 0 returns no rows, while the eager implementation
   returns the identity value, such as 0 for `sum`. The plan needs a left join from the
   full index of the result and a `fill_null` with the identity value. This join is only
   added for `sum`, `prod`, `all`, `any` and `count_nonzero`, because the other
   reductions have no identity value.
2. `argmin` and `argmax` have no aggregation in Narwhals. The tested plan filters the
   rows where the value equals the extreme value over the lane, and then takes the
   minimum index. This returns the first position for equal values, as NumPy does.
3. `prod` has no aggregation in Narwhals. It needs the native expression table, because
   `exp(sum(log(x)))` loses accuracy and does not handle zero or negative values.

A reduction with `axis=None` is a `select` with the aggregation, without `group_by`.

A reduction with `over` joins the value frame with the label frame of the axis. It
groups by the index columns that stay and by the remaining label columns. The grouped
label rows get a new row index, as in the lazy `pivot`.

### Plan size

Each binary operation adds one join per labeled axis for alignment, and one join for the
values. In the measurement, a chain of 8 additions on a 300 by 300 array took 603 ms. A
hash join on all index columns costs more than the same elementwise operation on an
array, and this conflicts with G4 for dense numeric code. Four measures limit the cost.

1. Skip alignment for label frames that are the same objects, as in stage 8.
2. Add a scalar operand as a literal, as in stage 8.
3. Document `collect` as the method that ends the current plan and stores its result.
4. State in the user guide that the lazy implementation fits relational work, and that
   `convert` to the eager implementation fits dense numeric loops.

The value join stays necessary for two arrays with the same label objects, because the
rows of two lazy frames have no common order.

### Methods that return Python values

`equals`, `shape`, `__bool__`, `__int__`, `__float__` and `__index__` return Python
values, so each call collects the plan. This matches the statement in the README that a
computation is resolved when its values are converted to an eager form. The
documentation of each method must state that the call collects.

`shape` is the most frequent of these calls. In the existing operations, the shape frame
is built from label frames and other shape frames only, so its collect does not read the
value frame. New operations must keep this property.

### Backend coverage

The lazy implementation was run with three label frame types.

| Label frames | Result                                                                                     |
| ------------ | ------------------------------------------------------------------------------------------ |
| Polars       | All existing tests pass.                                                                   |
| pandas       | Creation, binary operation with alignment, `pivot` and `unpivot` returned correct results. |
| PyArrow      | Creation works. All other operations fail with D14.                                        |

DuckDB was tested as a lazy engine on the Narwhals level, with frames from
`DataFrame.lazy(backend="duckdb")`. Window expressions with `order_by`, `group_by`,
`concat` and `with_row_index` returned correct results. Two plans raised a DuckDB
`BinderException` about a column reference: a cross join, and an anti-join followed by a
`select` of a literal. Both forms are in use in the lazy implementation, so stage 11
must find the cause and a form that works on both backends.

## Performance improvements

The items in this section come from measurements of the existing code. The improvements
have an identifier that the stages refer to. As in [Measurements](#measurements), only
the ratios are meaningful.

### Fixed cost per operation

The times are for a one-dimensional NumPy array with 1 000 entries and one integer label
column.

| Operation                             | Time    |
| ------------------------------------- | ------- |
| NumPy `v + v` on the bare values      | 0.5 µs  |
| `array_api_compat.array_namespace`    | 1.4 µs  |
| `from_values_and_labels` of the class | 1.6 µs  |
| `sin(x)`                              | 8 µs    |
| `x + 1`                               | 23 µs   |
| `x[:500]`                             | 30 µs   |
| `x[{"id": 3}]`                        | 380 µs  |
| `x[nw.col("id") < 500]`               | 591 µs  |
| `x + x`                               | 1056 µs |
| `x + x`, with a check for same frames | 18 µs   |

`x + x` costs about 2000 times more than the NumPy addition, because the alignment joins
the label frames. A check with `is` for the same frame objects removed most of this
cost. This is level 1 of [Label identity](#label-identity) in stage 1.

### Label comparison under JIT compilation

JAX selects a compiled function by the tree structure of its arguments, and the label
frames are part of the tree structure. When an argument has a new `Labels` object, JAX
calls `Labels.__eq__` to compare it with the cached structure. `Labels.__eq__` joins
each pair of frames with `narwhals_df_equals`. The result of a jitted function has a new
`Labels` object that contains the frames of the input, so a chain of jitted calls runs
the join at each call.

The label frames in the measurement have an integer column and a string column. The
jitted function is a multiplication.

| Case                                        | 1 000 entries | 1 000 000 entries |
| ------------------------------------------- | ------------- | ----------------- |
| Bare values                                 | 0.05 ms       | 0.55 ms           |
| Same `Labels` object                        | Not measured  | 0.53 ms           |
| New `Labels` object, frames with equal rows | Not measured  | 167 ms            |
| Chain of calls                              | 2.29 ms       | 156 ms            |
| Chain of calls, with `is` check per frame   | 0.043 ms      | 0.418 ms          |

With the `is` check, the chain compared no frames with a join. `labels_are_equal` from
stage 1 starts with this check, which corrects D19. A call with new frames that have
equal rows still compares the rows, with the cost of level 2 in
[Label identity](#label-identity).

### P1: positions of a filter as a slice

An index with an expression or a mapping filters the label frame and gathers the values
with the positions of the selected rows. A filter keeps the row order, so the positions
are increasing. When `last - first + 1` equals the number of positions, the positions
are a contiguous range, and a slice selects the same entries. A slice of a NumPy array
is a view and does not copy the values. Under `jax.jit`, a slice has static bounds, so
the executable contains no position array. The gather that the slice replaces took 1.4
ms for 1 000 000 entries. The check costs a constant time after the filter.

A boolean mask from a `select` with `np.flatnonzero` was tested as an alternative to the
filter with a row index. It took 109 µs against 297 µs for 1 000 rows, but 1979 µs
against 1291 µs for 1 000 000 rows, so the filter stays.

### P2: `pivot` with codes and a scatter

`pivot` calls `unique(maintain_order=True)` two times. It then runs a cross join of the
unique rows, a left join with the long frame, a sort and a collect. For a long frame
with 1 000 by 1 000 entries in random order, it took 137 ms.

In the alternative, the unique rows of the kept columns and of the pivot columns each
get a row index. Two joins give each row of the long frame its codes `k` and `p`. A
scatter `positions[k * n_pivot + p] = row` gives the position of each entry. This took
51 ms and returned the same result. A `bincount` of the flat codes shows a missing entry
as 0 and a repeated row as a count above 1. This gives the check for unique labels from
stage 5 without an extra join. The scatter does not depend on the row order of the
joins, see D17.

### P3: `unpivot` with repeat and tile

`unpivot` runs a cross join of the label frames and a sort. For 1 000 by 1 000 entries,
it took 16.8 ms. In the alternative, each label frame is indexed with the positions from
`np.repeat` or `np.tile`, and the frames are combined with a horizontal `concat`. This
took 7.4 ms and returned the same labels.

### P4: lazy `values()` with a scatter

The lazy `values()` creates a dense index frame with `np.indices`, joins the value frame
onto it, sorts and collects. After one addition of two 1 000 by 1 000 arrays, this took
110.5 ms. In the alternative, one expression computes the flat position from the index
columns and the strides. The position and value columns are collected, and the values
are placed with a NumPy scatter. This took 27.9 ms and returned the same result.

The scatter needs two checks. The number of rows must equal the size of the array, and a
`bincount` of the positions must have no count above 1. Together, they replace the test
for null values in `values()`. The lazy creation keeps its `np.indices` form, which took
1.2 ms against 3.2 ms for an expression with row indices.

### P5: one collect for all frames

`LazyFrameLabeledArray.collect()` collects the label frames, the value frame and the
shape frame one at a time. `pl.collect_all` collects several lazy frames in one call,
and it can share common parts of the plans. Narwhals has no `collect_all`, so this uses
the native function of the backend where it exists, as in the
[deferred implementation](#structure-1). This item was not measured.

### Scaling benchmarks

A directory `benchmarks` contains scripts that measure the main cases at 10 000, 100
000, 1 000 000 and 10 000 000 entries. They do not run with the test suite. A separate
workflow runs them on `workflow_dispatch` and one time each week. The workflow stores
the times as a JSON file in a workflow artifact.

The cases are:

1. A binary operation at each of the three levels of alignment, with integer labels and
   with string labels. It runs with eager NumPy, eager JAX under `jax.jit`, and lazy
   Polars.
2. `pivot` and `unpivot` of a long frame in random order with two axes.
3. The chain from [Measurement of a chain](#measurement-of-a-chain), with the eager and
   the deferred implementation.
4. A lazy `sum` over one axis of an array that is read with `pl.scan_parquet`, compared
   with the eager implementation on the same file.
5. A chain of jitted calls, which measures the cost per call from
   [Label comparison under JIT compilation](#label-comparison-under-jit-compilation).
6. A binary operation with ten label columns, because the join cost increases with the
   number and the type of the label columns.
7. The operations from [Fixed cost per operation](#fixed-cost-per-operation), at 1 000
   entries only.
8. A chain of index operations on an `IndexedArray`, from stage 12.

The script reports the ratio of the times of two sizes that differ by a factor of 10. It
exits with an error when a ratio is above 20. A linear or `n log n` cost gives a ratio
near 10, and a quadratic cost gives a ratio near 100. The limit is high because times on
a shared machine vary.

## Indexed arrays

### Purpose

G6 describes an implementation that holds eager values and applies index operations
lazily, so that several slicing and reshaping operations do not copy the values each
time. A second source of copies is a change of the chunk layout. `concat` copies each
input into a new buffer, and a `concat` of two slices is a copy, although the result
contains the same values in the same order. Data from a file reader or a stream arrives
in batches, and an array of all batches needs a `concat`.

Both sources of copies have the same solution. An array keeps its existing buffers and a
pending index into them, and it applies the index only when an operation needs the
values. This plan therefore proposes one value array type for both, `IndexedArray`. It
follows the array API, so the eager implementation holds it as its value array. See
[Design decision](#design-decision). The pending label operations of G6 are in the
[Deferred implementation](#deferred-implementation).

### Measurements of copies

The following numbers were measured with NumPy values, Polars label frames, and 4 chunks
of 250 000 entries.

| Operation                                                           | Time    |
| ------------------------------------------------------------------- | ------- |
| `np.concatenate` of the 4 value chunks                              | 0.75 ms |
| `nw.concat` of the 4 label frames, which keeps 4 chunks             | 0.18 ms |
| `pl.concat` of the 4 label frames with `rechunk=True`               | 3.1 ms  |
| Slice of a label frame with 1 000 000 rows, which shares the buffer | 0.03 ms |
| Addition of the full array                                          | 0.98 ms |
| Addition per chunk                                                  | 0.87 ms |
| Sum of the full array                                               | 0.55 ms |
| Sum per chunk, followed by a sum of the 4 results                   | 0.59 ms |

An operation per chunk costs about as much as the same operation on the full array.

A slice of a NumPy array is a view, but a slice of a JAX array outside `jax.jit` is a
copy. For an array with 1 000 000 values, 64 slices that cover the array took 0.008 ms
with NumPy and 3.2 ms with JAX. One copy of the full JAX array took 0.45 ms. A pending
slice is therefore also useful without chunks, for JAX values.

### Rechunking in Polars

The rules below were read in the source of Polars 1.39.3, which is the version in
`uv.lock`, and checked with experiments. A rechunk is a concatenation of all chunks into
one chunk, which copies the data.

1. No operation rechunks because of the number of chunks. Slices, filters,
   `with_columns` and lazy `select` keep the chunks of their input, also with 1000
   chunks. A filter that selects no row in a chunk keeps that chunk as an empty chunk.
2. Concatenation does not rechunk. `pl.concat`, `read_parquet` and `scan_parquet` have a
   `rechunk` argument with the default `False`. `vstack` adds the chunks of the other
   frame. `extend` instead copies into the existing buffer. The documentation recommends
   a `rechunk` after many `vstack` calls.
3. A binary operation aligns the chunk layouts of its operands in `align_chunks_binary`.
   Equal chunk lengths are used without a change. When one operand has one chunk, it is
   sliced at the boundaries of the other operand, which does not copy. When both
   operands have more than one chunk with different boundaries, the left operand is
   rechunked and then sliced at the boundaries of the right operand.
4. A `DataFrame` requires the same chunk lengths in all columns. `should_rechunk` checks
   this, and `align_chunks_par` rechunks the columns when they differ.
5. A gather of numeric values does not rechunk. For each index, a binary search on the
   cumulative chunk lengths finds the chunk. The result has one chunk. A gather of a
   random permutation of 1 000 000 values took 5.0 ms from 1 chunk, 11.4 ms from 4
   chunks and 19.3 ms from 64 chunks.
6. A gather of nested values rechunks first when the number of values divided by the
   number of indices is larger than 64. The environment variable
   `POLARS_GATHER_RECHUNK_RATIO` changes this ratio. A gather of struct values always
   rechunks.
7. A sort, a `group_by` and `unique` return new chunks. In the experiment, a sort
   returned 4 chunks and the other two returned 1 chunk, for each number of input
   chunks.
8. `to_numpy` returns a view for one numeric chunk without nulls. For more chunks it
   copies, and with `allow_copy=False` it raises an error.

Polars therefore keeps chunks until an operation needs contiguous data, and it gives the
user explicit control with `rechunk`. It has no limit on the number of chunks.

### Design decision

The pending index is in an array type that follows the array API, and not in an
implementation of the protocol. Two alternatives are rejected.

1. Position maps for the values in an implementation of the protocol.
2. A chunked implementation of the protocol, `ChunkedFrameLabeledArray`, which holds a
   tuple of eager arrays.

The reasons are:

1. The README describes polder as a layer over array and DataFrame libraries, which does
   the computation in those libraries. Chunks and pending indices are properties of the
   value storage, so they belong in the array library.
2. G2 already requires that the eager implementation accepts each array that follows the
   array API. An `IndexedArray` then needs no code in polder, and the user selects it by
   the type of the values. Each new function in polder also needs one implementation
   less.
3. The label rules do not depend on chunks or on pending indices. Alignment compares the
   full label frames, and Polars already keeps the label frames in chunks.
4. Position maps are pending integer indices, and chunks are pending ranges over several
   buffers. One type with both kinds of index can combine an alignment, a slice and a
   `concat` without a copy in between.
5. An `IndexedArray` is useful outside polder, and the `array-api-tests` suite can test
   it, because it is a complete array API namespace.

An array type cannot postpone operations on the label frames. These are in the
[Deferred implementation](#deferred-implementation), which uses an `IndexedArray` for
its values when the user gives one.

A prototype of about 100 lines confirmed that the current eager implementation works
with a chunked array type. The prototype chunked along axis 0, implemented the
operators, `__getitem__` and `concat`, and called NumPy after a rechunk for all other
functions. The following operations returned correct results.

| Operation                                                    | Chunks of the result                                     |
| ------------------------------------------------------------ | -------------------------------------------------------- |
| `sin`, `x + x` and `x + 1`                                   | Kept                                                     |
| Slice on the chunk axis                                      | Kept, as views                                           |
| Index with a mapping and with an expression                  | Kept                                                     |
| Binary operation with alignment that reorders                | Rechunked, because of the integer array index in `align` |
| `unpivot`, `equals` and `convert` to the lazy implementation | Correct results                                          |
| `concat` in the namespace                                    | Kept, as views                                           |

The prototype showed three requirements on polder. `pld.from_values_and_labels` rejects
the array, which is D5. `values()` indexes with `...`, so `__getitem__` must expand
`...` to slices, or `values()` must return the value array without an index. `align`
indexes with an integer array also when the labels are equal, which is D7.

### Structure

`IndexedArray` has the following attributes.

| Attribute                                  | Content                                                                                                        |
| ------------------------------------------ | -------------------------------------------------------------------------------------------------------------- |
| `buffers`                                  | A tuple of arrays from one namespace, such as NumPy or JAX. The buffers are concatenated along the chunk axis. |
| `chunk_axis`                               | The number of the axis along which the buffers are concatenated                                                |
| `index`                                    | One map per axis. A map is `None` for no change, a list of ranges, or an integer array.                        |
| `layout`                                   | The chunk boundaries of the result on the chunk axis                                                           |
| `shape`, `dtype`, `device`, `ndim`, `size` | As in the array API, computed from the buffers and the maps                                                    |

A map on the chunk axis refers to positions in the concatenation of all buffers. A list
of ranges, such as `[(buffer 0, 100, 250000), (buffer 1, 0, 50000)]`, selects contiguous
runs of the buffers. An integer array selects single positions. A map on another axis
refers to positions in each buffer.

A chunk of the result is a group of runs between two boundaries of `layout`. A chunk
with one run is a slice of one buffer. A chunk with more than one run needs a `concat`
when its values are computed.

The values are chunked along one axis. Arrow and Polars also chunk along one dimension
only. A grid of chunks along all axes, as in Dask, multiplies the number of chunks, and
a binary operation must align the boundaries on each axis.

The structure has three invariants.

1. All buffers have the same data type, device and namespace, and the same lengths on
   all axes except the chunk axis.
2. A chunk is empty only in an array with length 0 on the chunk axis. Unlike Polars, a
   filter removes the empty chunks, because an empty chunk adds a Python call to each
   later operation.
3. Adjacent runs of the same buffer are merged into one run, so a split followed by a
   merge of the same buffer gives one slice.

`__array_namespace__` returns the namespace of the `IndexedArray` module. The namespace
accepts plain arrays of the buffer namespace as operands and treats each one as one
buffer. This is necessary because `array_api_compat.array_namespace` raises `TypeError`
for an `IndexedArray` and a NumPy array together.

### Pending operations

The following operations only change `index` and `layout`. They do not read or copy the
values.

1. `__getitem__` with a slice, an integer or an integer array, and `take`. A boolean
   mask is converted to an integer array first.
2. `flip` and `roll`. A `roll` on the chunk axis is two ranges.
3. `concat` on the chunk axis, which adds the buffers and the maps of the inputs. The
   maps on the other axes must be equal, else the inputs with a different map are
   computed first.
4. `expand_dims`, `squeeze`, `permute_dims`, `moveaxis` and `matrix_transpose`, which
   change the axis numbers.
5. A change of `layout`, such as the alignment of chunk layouts in a binary operation.

Two maps for one axis combine into one map. Two lists of ranges give a list of ranges. A
combination with an integer array gives an integer array, as `second[first]`. This costs
O(n) for an axis of length n. A gather of the values costs O(N), where N is the product
of all axis lengths. A chain of k reorders therefore costs k combinations of small maps
and one gather, instead of k gathers of all values.

Each other function computes the values of each chunk first. For a chunk, it indexes
each run of a buffer with its maps, and it uses `concat` when the chunk has more than
one run. A slice of a NumPy buffer is a view, so a chunk with one run and only ranges in
its maps is not copied.

An integer array on the chunk axis is applied with a gather from the buffers when the
number of indices is smaller than about 1/64 of the number of values. Else the buffers
are concatenated first. The ratio comes from the measurements below, with 1 000 000
values and a search on the buffer offsets with `np.searchsorted`. It is equal to the
ratio that Polars uses for nested values, and a setting can change it. The ratio for JAX
buffers must come from a separate benchmark.

| Buffers | Indices   | Concatenate and gather | Gather from the buffers |
| ------- | --------- | ---------------------- | ----------------------- |
| 4       | 1 000 000 | 10 ms                  | 83 ms                   |
| 4       | 15 625    | 0.66 ms                | 0.70 ms                 |
| 4       | 1 000     | 0.59 ms                | 0.04 ms                 |
| 64      | 1 000 000 | 7.8 ms                 | 143 ms                  |
| 64      | 15 625    | 0.85 ms                | 1.8 ms                  |
| 64      | 1 000     | 0.72 ms                | 0.25 ms                 |

### Gains of pending operations

The gain depends on the shape and on the operations.

1. For a one-dimensional array, n is equal to N, so a combination of two integer maps
   costs about as much as a gather. The gain is small.
2. For a 1000 by 1000 array with one reorder per axis, one gather took 4.8 ms with NumPy
   against 5.7 ms for two gathers. Under `jax.jit`, one gather took 0.6 ms against 1.8
   ms. See [Measurements](#measurements).
3. A layout change of an array whose chunks are slices of one buffer only changes the
   runs. A split of 1 000 000 values into 64 chunks, followed by a split into 4 chunks,
   took 0.82 ms with NumPy when each step created its chunks, and 0.10 ms with pending
   runs. With JAX, the times were 7.5 ms and 1.1 ms.
4. Under `jax.jit`, the label frames are static, because `EagerFrameLabeledArray`
   registers them as metadata of the pytree. The alignment and the maps are therefore
   computed during tracing, so the join runs one time per compilation and not on each
   call. Each map is a NumPy array that XLA stores as a constant in the executable. A
   chain of 4 reorders on one axis with 100 000 entries gave an executable of 1 142 kB,
   and the combined map gave 289 kB. The eager implementation with plain arrays stores
   one map for each reorder. Maps for different axes cannot be combined, so a gather
   with `np.ix_` has the same size as one gather per axis.
5. The gain increases with the number of axes and the length of the chain. An index that
   selects a small part of a large array has the largest gain, because the full values
   are never copied.

Postponement does not remove the join. Alignment still needs the permutation, so the
levels from [Label identity](#label-identity) are still necessary. A copy is also still
necessary for each real reorder, because NumPy cannot express an arbitrary permutation
as a view. An `IndexedArray` can only postpone and combine the copies.

### Rules per function

Each function in the namespace has a rule. A function without a rule computes all
chunks, concatenates them, and calls the function of the buffer namespace. This fallback
makes the namespace complete from the start. The rules in the table are added one at a
time, in the order of their benefit.

| Function                                              | Rule                                                                                       | Copies of the values                   | Polars                                                       |
| ----------------------------------------------------- | ------------------------------------------------------------------------------------------ | -------------------------------------- | ------------------------------------------------------------ |
| Slice, integer, integer array or `take`               | Pending, see [Pending operations](#pending-operations)                                     | None                                   | Slices keep chunks. A gather returns one chunk.              |
| `concat` on the chunk axis                            | Pending                                                                                    | None                                   | Same, with `rechunk=False`                                   |
| `stack` on a new axis that becomes the chunk axis     | Each input becomes one buffer with `expand_dims`                                           | None                                   | No equivalent                                                |
| `flip`, `roll`, `permute_dims`, `moveaxis`            | Pending                                                                                    | None                                   | No equivalent                                                |
| Elementwise function of one array                     | Function per chunk                                                                         | Output only                            | Same                                                         |
| Elementwise function of more arrays                   | Align the layouts to the operand with the fewest chunks, then apply the function per chunk | Output only, or one copy of an operand | Rechunks the left operand when both have more than one chunk |
| Reduction over other axes                             | Reduction per chunk                                                                        | Output only                            | No equivalent                                                |
| Reduction over the chunk axis                         | Reduction per chunk, then a combination of the partial results                             | Partial results only                   | Not checked                                                  |
| `cumulative_sum`, `cumulative_prod` on the chunk axis | Function per chunk, then add or multiply the last result of the previous chunks            | Output only                            | Not checked                                                  |
| `diff` on the chunk axis                              | Function per chunk, plus one difference at each boundary between two chunks                | Output only                            | Not checked                                                  |
| `reshape` and `sort` on the chunk axis                | Concatenate, then the function of the buffer namespace                                     | One                                    | Rechunks for a sort of some data types                       |

The reductions over the chunk axis combine their partial results as follows.

1. `sum`, `prod`, `min`, `max`, `all`, `any` and `count_nonzero` apply the same
   reduction to the partial results.
2. `mean` is the sum of the partial sums, divided by the length of the axis.
3. `var` and `std` use the parallel algorithm of Chan, Golub and LeVeque, which combines
   a count, a mean and a sum of squared differences per chunk. A sum of squares followed
   by one subtraction loses accuracy.
4. `argmin` and `argmax` add the offset of each chunk to its result, and select the
   result of the chunk with the extreme value.

### Layout alignment

An elementwise function of two operands with different chunk boundaries first gives both
operands one layout. Equal layouts are used without a change. For different layouts, the
result has the layout of the operand with the fewest chunks, which is the target
operand. For equal numbers of chunks, the left operand is the target operand. This keeps
the number of chunks at the minimum of the two operands, so a chain of operations does
not increase it.

The layout of the other operand is changed to the target layout as a pending operation,
so this step only changes its runs. When the function is applied, a target chunk can
contain runs of more than one buffer of the other operand. These runs are combined in
one of two ways.

1. **Output argument.** The `IndexedArray` allocates the output chunk and applies the
   function to each run, with the `out` argument of the NumPy function. The runs are
   views, so the other operand is not copied. The array API has no `out` argument, so
   this way is only available for NumPy buffers.
2. **Concatenation.** The runs of the other operand are concatenated for each target
   chunk, or all of its buffers are concatenated one time, and the function is applied
   per chunk. Both use only array API functions.

When the runs of the other operand come from one buffer, the merge of adjacent runs
gives one slice per target chunk, so no concatenation is necessary.

The output argument makes one Python call per run, so it is slow for many short runs.
The `IndexedArray` uses it for NumPy buffers when the mean length of a run is at least
`min_chunk_length` (see [Chunk length limit](#chunk-length-limit)). In all other cases
it concatenates all buffers of the other operand one time.

The strategies were measured for an addition of two NumPy arrays with 1 000 000 values
and random boundaries. The table gives the median time and the number of chunks of the
result. An addition without chunks took 0.95 ms.

| Chunks of the operands | Union of the boundaries, views only | Polars rule          | Fewest chunks, concatenation of all buffers | Fewest chunks, output argument |
| ---------------------- | ----------------------------------- | -------------------- | ------------------------------------------- | ------------------------------ |
| 4 and 4                | 1.27 ms, 7 chunks                   | 1.75 ms, 4 chunks    | 1.73 ms, 4 chunks                           | 1.16 ms, 4 chunks              |
| 4 and 64               | 1.81 ms, 67 chunks                  | 1.81 ms, 64 chunks   | 1.74 ms, 4 chunks                           | 1.36 ms, 4 chunks              |
| 64 and 64              | 2.00 ms, 127 chunks                 | 1.94 ms, 64 chunks   | 2.02 ms, 64 chunks                          | 1.73 ms, 64 chunks             |
| 16 and 1024            | 10.9 ms, 1039 chunks                | 3.69 ms, 1024 chunks | 2.33 ms, 16 chunks                          | 2.82 ms, 16 chunks             |
| 1024 and 1024          | 11.9 ms, 2046 chunks                | 3.07 ms, 1024 chunks | 3.10 ms, 1024 chunks                        | 7.63 ms, 1024 chunks           |

When one operand has one chunk, Polars slices that chunk at the boundaries of the other
operand, which is free but keeps all chunks. The target rule instead gives a result with
one chunk.

| Chunks of the operands | Polars rule          | Fewest chunks, concatenation of all buffers | Fewest chunks, output argument |
| ---------------------- | -------------------- | ------------------------------------------- | ------------------------------ |
| 1 and 4                | 1.51 ms, 4 chunks    | 4.27 ms, 1 chunk                            | 1.03 ms, 1 chunk               |
| 1 and 64               | 1.10 ms, 64 chunks   | 4.69 ms, 1 chunk                            | 1.73 ms, 1 chunk               |
| 1 and 1024             | 2.79 ms, 1024 chunks | 4.55 ms, 1 chunk                            | 3.48 ms, 1 chunk               |
| 1 and 4096             | 4.81 ms, 4096 chunks | 4.40 ms, 1 chunk                            | 6.49 ms, 1 chunk               |

The ways that only use array API functions were measured in a second benchmark, with the
target layout from the left operand. The times are medians in milliseconds. JAX ran
without `jax.jit` on the CPU.

| Values | Chunks of the operands | Concatenation per target chunk | Function per run, then concatenation of the results | Concatenation of all buffers | Output argument |
| ------ | ---------------------- | ------------------------------ | --------------------------------------------------- | ---------------------------- | --------------- |
| NumPy  | 4 and 64               | 2.79                           | 2.28                                                | 4.17                         | 1.48            |
| NumPy  | 16 and 1024            | 2.64                           | 3.73                                                | 1.99                         | 2.79            |
| NumPy  | 64 and 64              | 1.69                           | 1.79                                                | 1.77                         | 1.64            |
| JAX    | 4 and 64               | 3.66                           | 12.4                                                | 3.99                         | Not available   |
| JAX    | 16 and 1024            | 31.7                           | 129                                                 | 14.2                         | Not available   |
| JAX    | 64 and 64              | 12.7                           | 25.9                                                | 10.1                         | Not available   |

The two benchmarks used other random layouts, so the times of the two tables differ for
the same chunk counts. A chain of 29 additions with operands of 4 to 64 chunks and
random layouts shows the effect on the number of chunks.

| Strategy                                                                     | Time        | Chunks of the result |
| ---------------------------------------------------------------------------- | ----------- | -------------------- |
| Union of the boundaries                                                      | 136 ms      | 1028                 |
| Polars rule                                                                  | 61 to 68 ms | 35 to 50             |
| Fewest chunks, concatenation of all buffers                                  | 68 to 71 ms | 4 to 5               |
| Fewest chunks, output argument                                               | 49 to 52 ms | 4 to 5               |
| Fewest chunks, output argument or concatenation with `min_chunk_length=4096` | 45.5 ms     | 4                    |

Six conclusions follow from these numbers.

1. A split at the union of the boundaries copies nothing, but the number of chunks grows
   with each new layout. In the chain, this made it the slowest strategy.
2. The target operand with the fewest chunks keeps the number of chunks low, and it is
   faster than the Polars rule in the chain.
3. The output argument is the fastest way for long runs, and the slowest for short runs.
4. The combination of the output argument and a concatenation was the fastest in the
   chain.
5. Without the output argument, no array API way is the fastest in all cases. A
   concatenation of all buffers was the fastest or close to the fastest for JAX, where
   each call costs about 50 us. The function per run makes the most calls and was the
   slowest for JAX.
6. For NumPy, the output argument was between 3 and 35 percent faster than the fastest
   array API way, except for many short runs.

The ranges in the chain table are from repeated runs of the same benchmark. The numbers
are for a benchmark with plain lists of arrays, so an `IndexedArray` class adds a cost
per chunk to all strategies.

### Chunk length limit

The cost per chunk is the cost of one Python call to the buffer namespace, and it is
different for each namespace. The following numbers are the extra time per chunk for an
addition of an array with 1 000 000 values, compared to the same addition without
chunks.

| Namespace                  | Extra time per chunk | Time per value |
| -------------------------- | -------------------- | -------------- |
| NumPy                      | 0.4 to 1.5 us        | 0.7 to 1.0 ns  |
| JAX without `jax.jit`, CPU | 48 to 61 us          | 0.4 to 1.1 ns  |

A limit on the number of chunks does not describe this cost, because 1000 chunks of 1
000 000 values have a small cost per value, and 64 chunks of 100 values have a large
cost per value. The limit is therefore a minimum mean chunk length, `min_chunk_length`.
An operation that returns an `IndexedArray` with a mean chunk length below
`min_chunk_length` merges its chunks into one chunk. For a pending operation, the merge
only changes `layout`. Creation and `concat` also apply the limit. The same value
selects the output argument or a concatenation in [Layout alignment](#layout-alignment).

The default is different for each namespace, and the user can change it.

1. For NumPy, the proposed default is 8192 values. The cost of a call is then about 10
   percent of the cost of the computation on the chunk.
2. For JAX without `jax.jit`, a call costs as much as about 50 000 to 130 000 values.
   The proposed default is 2^20 values, so a JAX array is only chunked when its chunks
   are large.

A stream of 1000 batches of 1000 NumPy values, followed by 10 elementwise operations,
took 21.2 ms without the limit. With a limit of 1024 or more values, the batches were
merged one time, and the same operations took 12.1 ms. The same operations on one array
without chunks took 11.6 ms. The defaults must be measured again with the `IndexedArray`
class, because the class adds a cost per chunk.

### Interface

1. `IndexedArray(buffers, chunk_axis=0)` creates an array from a sequence of arrays,
   with one chunk per buffer.
2. `compute()` returns one array of the buffer namespace, with all pending maps applied.
3. `__array__` and `__dlpack__` call `compute`, because the receiver expects contiguous
   data.
4. `IndexedArray.from_polars(series)` creates one buffer for each chunk of a Polars
   series. `to_numpy` on one chunk of `get_chunks` returned a view for a numeric chunk
   without nulls. For 4 chunks, this took 0.01 ms against 0.74 ms for `to_numpy` on the
   full series. PyArrow has `ChunkedArray.chunks` for the same purpose.

### Location

`IndexedArray` is in a subpackage `polder.indexed` that does not import other polder
modules. It can move to a separate package later without a change in polder. polder
itself has no code that checks for an `IndexedArray`.

An `IndexedArray` with JAX buffers is registered as a pytree, with the buffers as
children, and the maps, the layout and `chunk_axis` as metadata. The maps are NumPy
arrays, so they are combined during tracing. The number of buffers is part of the tree
structure, so `jax.jit` compiles the function again when the number of buffers changes.

### Dask arrays

Dask is a library for chunked arrays, and the eager implementation already accepts Dask
arrays. Creation, `sin` and a binary operation returned Dask arrays, and
`da.concatenate` kept the chunks. Dask is not a replacement for `IndexedArray`, because
Dask builds a task graph and runs it on `compute`. An addition of two arrays with 1 000
000 entries in 4 chunks took 7.8 ms with `compute`, against 1.2 ms in NumPy. A chain of
8 additions took 14.1 ms against 8.1 ms.

Dask arrays are added to the eager tests in stage 12. `IndexedArray` is necessary,
because no function of polder may depend on Dask or on another specific array backend.

### Stage 12: indexed arrays

1. Add `polder.indexed.IndexedArray` with its namespace and the fallback rule. This
   stage needs the corrections of D5 and D7 from stage 1.
2. Run the `array-api-tests` suite against the namespace.
3. Add the pending operations and the combination of maps.
4. Add the layout alignment and the chunk length limit, and measure the defaults of
   `min_chunk_length` with the class.
5. Add the rules per function in the order of the table in
   [Rules per function](#rules-per-function). The rules without a copy come first,
   because they are the reason for the type.
6. Add `IndexedArray` and Dask to the `value_array_type` fixture for the eager tests.
7. Add `from_polars` and the creation from a PyArrow chunked array.

**Tests.** The `array-api-tests` suite runs against the namespace of `IndexedArray`. The
full eager case table runs with `IndexedArray` and Dask values. Structural tests count
the gathers in the jaxpr of a chain of index operations, and the copies in a chain of
binary operations with another layout.

## Deferred implementation

### Purpose

The label operations are the largest cost of the eager implementation. A Polars join of
1 000 000 rows took 39 ms with integer labels and 79 ms with string labels, against 1 ms
for the addition of the values. See [Measurements](#measurements). A query engine can
reduce this cost when it sees a chain of label operations as one query. It can then move
a filter in front of a join, so that the join has fewer rows. The deferred
implementation gives the DataFrame backend this chain. This is the third implementation
that G6 describes.

### Measurement of a chain

The benchmark has four arrays with 1 000 000 entries each. The label frames have an
integer column and a string column with 100 groups, in a different random order for each
array. The user code is:

```python
result = a + b
result = result[nw.col("group").is_in(selected)]
result = result + c[nw.col("group").is_in(selected)]
result = result[nw.col("id") % 2 == 0]
result = result * d[nw.col("group").is_in(selected) & (nw.col("id") % 2 == 0)]
values = result.values()
```

The filters select 10 percent and then 50 percent of the rows, so the result has 50 000
entries. Each operand gets the same filters, because an alignment needs the same rows in
both arrays. All variants returned the same labels and values.

| Variant                                                                  | Time          |
| ------------------------------------------------------------------------ | ------------- |
| The current eager implementation                                         | 222 ms        |
| Eager label frames in the order of the user code                         | 190 to 208 ms |
| Eager label frames, with all filters moved to the start by hand          | 111 ms        |
| Lazy label frames, with the values computed at each operation            | 201 ms        |
| Lazy label frames, with the values computed at the end                   | 42 to 50 ms   |
| Lazy label frames, with the values computed at the end, streaming engine | 58 ms         |

The optimized Polars plan for the lazy label frames applied both filters to all four
inputs before the first join, so each join had 50 000 rows on each side.

Three conclusions follow from these numbers.

1. Lazy label frames made this chain 4 to 5 times faster.
2. The gain needs a deferred computation of the values. An operation that computes
   values must collect the positions of its operands, and this ends the query before the
   later filters are known. With values computed at each operation, the lazy label
   frames gave no gain.
3. The filters at the start gave about half of the gain. The remaining part comes from
   one query instead of a query per step, and it was not split further.

### Structure

A `DeferredFrameLabeledArray` is a graph of array operations. The leaves are value
arrays, and the label frames are Narwhals lazy frames.

| Field            | Content                                                                                                                          |
| ---------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `_leaves`        | The value arrays of the graph, which are plain arrays or `IndexedArray` objects                                                  |
| `_node`          | The operation of the graph, such as an addition of two inputs, or a leaf                                                         |
| `_axis_frames`   | One lazy frame per axis. It contains the label columns, an `__order` column, and one position column for each leaf on that axis. |
| `_closed_frames` | The lazy frames of axes that an operation in the graph removes, such as the reduced axis of a reduction                          |

A position column states, for each row of the axis, the position of that row in the axis
of the leaf. The `__order` column states the order of the rows, because a lazy frame has
no row order. See D17.

The operations change the graph and the frames as follows.

1. An elementwise function aligns the axis frames of its inputs with a lazy join on the
   label columns, and keeps the position columns of all leaves. It adds a node for the
   function. Nothing is collected.
2. An index with an expression, a mapping or a slice is a lazy filter on the axis frame.
   A slice filters on a row index with `order_by="__order"`. All position columns of the
   axis are filtered together.
3. A reduction adds a node, and moves the frame of the reduced axis to `_closed_frames`.
   The positions of the reduced axis are still necessary for the gather of the leaves.
4. No operation computes the graph before a call of `values()`. The labels of each
   result follow from the labels of the inputs, because of the rule in
   [Shapes that depend on values](#shapes-that-depend-on-values).

`values()`, `labels()`, `equals` and the scalar conversions compute the array. The
computation has three steps.

1. All axis frames and closed frames of the graph are collected together. Narwhals has
   no `collect_all`, so this uses the native function of the backend where it exists,
   such as `pl.collect_all`, and one `collect` per frame otherwise.
2. Each leaf is gathered one time, with the position columns of all its axes. With an
   `IndexedArray` leaf, the gather is a pending map, which combines with other pending
   maps.
3. The nodes of the graph are evaluated in order with the functions of the array
   namespace.

The result is stored, so a second call does not compute again. `shape()` only collects
the row counts of the axis frames, and it does not evaluate the graph.

Under `jax.jit`, the label frames are static metadata, as in the eager implementation.
The queries are therefore collected during tracing, and the gathers and the graph are
traced as JAX operations.

### Relation to the other implementations

The lazy implementation already has lazy alignment and lazy index operations on frames
with index columns, so the deferred implementation reuses `polder/lazy/align.py` and the
index plans of stage 9. The difference is the values. The lazy implementation stores the
values in a frame, and each binary operation joins the value frames, which made a chain
of 8 additions on a 300 by 300 array take 603 ms against 69 ms for the eager
implementation. The deferred implementation computes the values with the array
namespace, so it has no value joins.

The eager implementation stays the reference for the label rules, and it is the
implementation for code that needs each result at once, such as a loop that inspects the
values after each step.

### Stage 13: deferred implementation

1. Add `DeferredFrameLabeledArray` with the graph, the axis frames and the computation.
   This stage needs the lazy index operations from stage 9.
2. Add the elementwise functions and the index operations, which do not collect.
3. Add the reductions with closed frames, then the other functions in the order of
   stages 4 to 7.
4. Run the shared tests in `tests/operations`, with the eager implementation as the
   reference.
5. Add the chain from [Measurement of a chain](#measurement-of-a-chain) to the
   benchmarks.

**Tests.** The deferred test of the case table runs each entry. A structural test checks
that a chain of operations collects one time for each call of `values()`, which detects
a change that collects too early.

### Stage 14: NumPy protocols

1. Replace `__array_ufunc__ = None` with the handler for `__call__` and `reduce`. A
   NumPy array operand with more than zero dimensions returns `NotImplemented`.
2. Add `__array_function__` with the registry and the adapters for the functions from
   stages 3 to 7.
3. Add the messages for the NumPy functions that have no polder function.

**Tests.** Each registered NumPy function gets a test that the NumPy call is equal to
the polder call. A completeness test checks that each registered function has a polder
function in `polder.__all__`. Each ufunc that has a polder function with the same name
gets the same test. The results in the table of [NumPy protocols](#numpy-protocols) get
a regression test, and the dispatch gets a test under `jax.jit`. A structural test
checks that the dispatch adds no join.

## Stage order

Stage 0 comes first. The type check in CI then applies to all code of the later stages,
and the new code uses the PEP 695 syntax from the start.

The order of the other stages follows from three rules.

1. A defect is corrected before a function is added on top of it. Stage 1 and stage 8
   therefore contain no new functions.
2. Each eager stage is complete before the lazy stage for the same functions, because
   the eager result is the reference in the lazy tests.
3. Inside each implementation, the functions with a simple label rule come first. The
   functions that change the shape and need new arguments come later, so that the open
   questions about their labels do not block the other work.

Stage 12 adds the value array type for G6. It comes last, because it is not necessary
for the other goals. Its fallback rule makes it complete from the start, so it can start
after stage 1 when the need is larger.

Stage 13 adds the deferred implementation for G6. It needs the lazy index operations
from stage 9 and the label rules from stages 2 to 7, so it comes after them. It does not
need stage 12.

Stage 8 does not depend on stages 2 to 7. It can start when stage 1 is complete, if the
lazy defects have a higher priority than the new eager functions.

Stage 14 needs the functions that it maps, so it comes after stage 7. The lazy
implementation gets it with the functions of stage 10, because the handlers call the
dispatching functions.

The performance items are in the stages that change the same code: P1 and the label
comparison in stage 1, P2 and P3 in stage 5, and P4 and P5 in stage 8.

## Open questions

1. Should integer overflow in the lazy implementation stay a documented difference
   between backends?

2. Which factor limits the matrix of the padded form of a reduction with `over`? A small
   factor protects the memory, and a large factor accepts more skewed groups. Stage 4
   measures a default.
