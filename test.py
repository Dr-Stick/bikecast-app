import time

started = time.perf_counter()

print(5 + 6)

ms = (time.perf_counter() - started) * 1000
print(ms)
