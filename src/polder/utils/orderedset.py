from collections.abc import Iterable

from immutabledict import immutabledict

type OrderedSet[T] = immutabledict[T, None]


def orderedset[T](items: Iterable[T]) -> OrderedSet[T]:
    return immutabledict.fromkeys(items)
