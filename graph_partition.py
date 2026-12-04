from maxcut_bruteforce import cut_value


def balanced_min_cut(n, edges):
    best = len(edges) + 1
    best_all = []
    for i in range(2 ** n):
        x = format(i, f'0{n}b')
        c = cut_value(x, edges)
        if x.count('1') == n//2:
            if c < best:
                best = c
                best_all = [x]
            elif c == best:
                best_all.append(x)

    return best, best_all

def penalty(x):
    d = x.count('1') - len(x) / 2
    return d ** 2

def partition_cost(x, edges, P):

    cut = cut_value(x, edges)
    p = penalty(x)
    return cut + P * p

def min_partition_cost(n, edges, P):
    best = float('inf')
    best_all = []
    for i in range(2 ** n):
        x = format(i, f'0{n}b')
        c = partition_cost(x, edges, P)
        if c < best:
            best = c
            best_all = [x]
        elif c == best:
            best_all.append(x)

    return best, best_all

def partition_diagonal(n, edges, P):
    cost_values = []
    for i in range(2**n):
        x = format(i, f'0{n}b')[::-1]
        c = partition_cost(x, edges, P)
        cost_values.append(c)
    return cost_values


if __name__ == "__main__":
    print(balanced_min_cut(4, [(1,2),(2,3),(3,4),(4,1),(1,3)]))
    assert penalty('0011') == 0
    assert penalty('1000') == 1
    assert penalty('1111') == 4
    assert penalty('0000') == 4
    edges4 = [(1, 2), (2, 3), (3, 4), (4, 1), (1, 3)]
    assert partition_cost('0011', edges4, 2) == 3
    assert partition_cost('1000', edges4, 2) == 5
    assert partition_cost('0000', edges4, 2) == 8
    assert partition_cost('0101', edges4, 2) == 4
    assert partition_diagonal(4, edges4, 2) == [8.0, 5.0, 4.0, 3.0, 5.0, 4.0, 3.0, 4.0, 4.0, 3.0, 4.0, 5.0, 3.0, 4.0, 5.0, 8.0]