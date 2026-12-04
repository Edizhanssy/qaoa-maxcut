
def cut_value(x, edges):
    c = 0
    for i, j in edges:
        zi = 1 - 2 * int(x[i-1])
        zj = 1 - 2 * int(x[j-1])
        z = zi * zj
        c += (1 - z) // 2
    return c


def brute_force(n, edges):
    # Single pass: track the best cut value and all bitstrings achieving it
    best = 0
    best_all = []
    for i in range(2**n):
        x = format(i, f'0{n}b')
        c = cut_value(x, edges)
        if c > best:
            best = c
            best_all = [x]
        elif c == best:
            best_all.append(x)

    return best, best_all

def cost_diagonal(n, edges):
    cut_values = []
    # going through all the bit strings (little-endian: node 1 = rightmost bit, like Qiskit)
    for i in range(2**n):
        x = format(i, f'0{n}b')[::-1]
        c = cut_value(x, edges)
        cut_values.append(c)
    return cut_values

if __name__ == "__main__":
    #x = "0101"
    edges = [(1,2), (2,3), (3,4), (4,1), (1,3)]
    #c = cut_value(x, edges)

    assert cut_value("0001", edges) == 2, cut_value("0001", edges)
    assert cut_value("0101", edges) == 4, cut_value("0101", edges)

    n = 4
    assert brute_force(n, edges) == (4, ['0101', '1010'])
    assert brute_force(3, [(1, 2), (1, 3), (2, 3)]) == (2, ['001', '010', '011', '100', '101', '110'])

    d = cost_diagonal(4, edges)
    print(sum(d) / len(d))






