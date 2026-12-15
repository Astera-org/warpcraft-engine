from __future__ import annotations

# Device-side randomness, in two forms.
#
# Stateless event streams: a kernel that needs a few draws for one event (a
# mob decision, a pickup despawn) seeds a fresh Warp RNG from that event's
# identity, so the same event always replays the same draws and nothing has
# to be stored between steps.
#
# Stateful MT19937 streams: banked maze resets and Globo climate keep one
# MT19937 state per world. Integer interval draws match NumPy RandomState;
# 53-bit uniform draws match Python random.Random when initialized with the
# same MT state.
import warp as wp


# Seed one event's RNG from up to four integer identity fields.
#
# Each field is multiplied by a different large prime (Teschner et al.'s
# spatial-hash primes, then 97 for the small salt) so neighbouring worlds,
# steps or cells land on unrelated seeds. Distinct events can still collide;
# a collision only correlates their draws. Callers pick a distinct salt per
# decision so one event's separate choices are not the same draw.
@wp.func
def spatial_hash_rng(seed: int, a: int, b: int, c: int, salt: int) -> wp.uint32:
    return wp.rand_init(seed + a * 73856093 + b * 19349663 + c * 83492791 + salt * 97)


@wp.struct
class Mt19937State:
    mt: wp.array2d(dtype=wp.uint32)
    cursor: wp.array(dtype=wp.int32)


@wp.func
def mt_next(state: Mt19937State, world: int) -> wp.uint32:
    cursor = state.cursor[world]
    if cursor == 624:
        for index in range(624):
            mixed = ((state.mt[world,index] & wp.uint32(0x80000000))
                     | (state.mt[world,(index+1)%624] & wp.uint32(0x7fffffff)))
            value = state.mt[world,(index+397)%624] ^ (mixed >> wp.uint32(1))
            if mixed & wp.uint32(1):
                value = value ^ wp.uint32(0x9908b0df)
            state.mt[world,index] = value
        cursor = 0
    value = state.mt[world,cursor]
    value = value ^ (value >> wp.uint32(11))
    value = value ^ ((value << wp.uint32(7)) & wp.uint32(0x9d2c5680))
    value = value ^ ((value << wp.uint32(15)) & wp.uint32(0xefc60000))
    value = value ^ (value >> wp.uint32(18))
    state.cursor[world] = cursor + 1
    return value


@wp.func
def mt_interval(state: Mt19937State, world: int, maximum: int) -> int:
    if maximum == 0:
        return 0
    mask = wp.uint32(maximum)
    mask = mask | (mask >> wp.uint32(1))
    mask = mask | (mask >> wp.uint32(2))
    mask = mask | (mask >> wp.uint32(4))
    mask = mask | (mask >> wp.uint32(8))
    mask = mask | (mask >> wp.uint32(16))
    value = mt_next(state,world) & mask
    while value > wp.uint32(maximum):
        value = mt_next(state,world) & mask
    return int(value)


@wp.func
def mt_uniform_double(state: Mt19937State, world: int) -> wp.float64:
    high = mt_next(state,world) >> wp.uint32(5)
    low = mt_next(state,world) >> wp.uint32(6)
    return (wp.float64(high)*wp.float64(67108864.0)+wp.float64(low))/wp.float64(9007199254740992.0)
