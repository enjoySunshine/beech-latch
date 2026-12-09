import traceback
from tinygrad import Tensor, nn

def show(label, t):
    print(label, " ".join(f"{float(v):.7f}" for v in t.reshape(-1).numpy()))

def attempt(label, fn):
    try:
        show(label, fn())
    except Exception as exc:
        print(label, type(exc).__name__, exc)

yarn = Tensor([1.0, 0.0, -1.0, 2.0])
pair = Tensor([1.0, -1.0])
bolt = Tensor([2.0, -1.0, 0.5, 1.5, 0.0, -2.0])

show("和", yarn.sum().reshape(1))
attempt("平", lambda: yarn.pair_fold())
attempt("斜", lambda: nn.TwillFold()(yarn))
attempt("短平", lambda: pair.pair_fold())
attempt("短斜", lambda: nn.TwillFold()(pair))
attempt("六平", lambda: bolt.pair_fold())
attempt("六斜", lambda: nn.TwillFold()(bolt))

def last_grad(twill):
    x = Tensor([1.0, 0.0, -1.0, 2.0])
    y = nn.TwillFold()(x) if twill else x.pair_fold()
    y[-1].backward()
    return x.grad

def sum_grad(twill):
    x = Tensor([1.0, 0.0, -1.0, 2.0])
    y = nn.TwillFold()(x) if twill else x.pair_fold()
    y.sum().backward()
    return x.grad

for label, fn in (("末平", lambda: last_grad(False)), ("末斜", lambda: last_grad(True)),
                  ("加平", lambda: sum_grad(False)), ("加斜", lambda: sum_grad(True))):
    try:
        show(label, fn())
    except Exception as exc:
        traceback.print_exc()
        print(label, type(exc).__name__, exc)
