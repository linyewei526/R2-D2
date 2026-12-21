import triton
import triton.language as tl


@triton.jit
def _publish(tokens, first, verify, gamma: tl.constexpr, lanes: tl.constexpr):
    i = tl.arange(0, lanes)
    valid = i < gamma
    row = tl.load(tokens + i, valid, 0)
    tl.store(first + i, row, valid)
    tl.store(verify + 1 + i, row, valid)


def publish(tokens, first, verify, gamma):
    _publish[(1,)](tokens, first, verify, gamma, triton.next_power_of_2(gamma))
