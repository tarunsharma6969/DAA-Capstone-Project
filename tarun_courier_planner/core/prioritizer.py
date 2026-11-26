"""
Phase 2A: Parcel Prioritization via Comparison Sorting
Implements Merge Sort (primary stable O(N log N) algorithm), Quick Sort, Heap Sort,
and Insertion Sort for comparative benchmarking in Phase 4.
"""

import random
from typing import Callable, List, TypeVar
from .domain import Parcel

T = TypeVar("T")
KeyFn = Callable[[T], object]


def _identity(val: T) -> T:
    return val


def urgency_sort_key(parcel: Parcel) -> tuple:
    """Orders by earliest deadline first, then highest tier, then highest value, then ID."""
    return (parcel.deadline_hours, -parcel.tier, -parcel.priority_value, parcel.parcel_id)


def merge_sort(items: List[T], key: KeyFn = _identity) -> List[T]:
    """
    Top-down Merge Sort: O(N log N) worst-case time, O(N) auxiliary space, guaranteed stable.
    """
    if len(items) <= 1:
        return list(items)
    mid = len(items) // 2
    left = merge_sort(items[:mid], key)
    right = merge_sort(items[mid:], key)

    merged: List[T] = []
    i = j = 0
    while i < len(left) and j < len(right):
        if key(left[i]) <= key(right[j]):
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1
    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged


def insertion_sort(items: List[T], key: KeyFn = _identity) -> List[T]:
    """In-place style Insertion Sort returning a sorted copy: O(N^2) worst-case, O(N) best-case."""
    arr = list(items)
    for i in range(1, len(arr)):
        current = arr[i]
        curr_key = key(current)
        j = i - 1
        while j >= 0 and key(arr[j]) > curr_key:
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = current
    return arr


def quick_sort(items: List[T], key: KeyFn = _identity) -> List[T]:
    """3-way Dutch National Flag randomized Quick Sort: O(N log N) expected time."""
    arr = list(items)
    rng = random.Random(2501010034)

    def _qsort(lo: int, hi: int) -> None:
        while lo < hi:
            pivot = key(arr[rng.randint(lo, hi)])
            lt, i, gt = lo, lo, hi
            while i <= gt:
                k = key(arr[i])
                if k < pivot:
                    arr[lt], arr[i] = arr[i], arr[lt]
                    lt += 1
                    i += 1
                elif k > pivot:
                    arr[gt], arr[i] = arr[i], arr[gt]
                    gt -= 1
                else:
                    i += 1
            if lt - lo < hi - gt:
                _qsort(lo, lt - 1)
                lo = gt + 1
            else:
                _qsort(gt + 1, hi)
                hi = lt - 1

    _qsort(0, len(arr) - 1)
    return arr


def heap_sort(items: List[T], key: KeyFn = _identity) -> List[T]:
    """Binary Max-Heap Sort: O(N log N) worst-case time, O(1) extra space, unstable."""
    arr = list(items)
    n = len(arr)

    def _sift_down(root: int, end: int) -> None:
        while True:
            child = 2 * root + 1
            if child >= end:
                return
            if child + 1 < end and key(arr[child]) < key(arr[child + 1]):
                child += 1
            if key(arr[root]) < key(arr[child]):
                arr[root], arr[child] = arr[child], arr[root]
                root = child
            else:
                return

    for start in range(n // 2 - 1, -1, -1):
        _sift_down(start, n)
    for end in range(n - 1, 0, -1):
        arr[0], arr[end] = arr[end], arr[0]
        _sift_down(0, end)
    return arr


SORT_REGISTRY = {
    "merge": merge_sort,
    "quick": quick_sort,
    "heap": heap_sort,
    "insertion": insertion_sort,
    "timsort": lambda seq, key=_identity: sorted(seq, key=key),
}


def prioritize_parcels(parcels: List[Parcel], algorithm: str = "merge") -> List[Parcel]:
    if algorithm not in SORT_REGISTRY:
        raise ValueError(f"Unsupported sorting algorithm '{algorithm}'. Choose from {list(SORT_REGISTRY)}.")
    return SORT_REGISTRY[algorithm](parcels, key=urgency_sort_key)
