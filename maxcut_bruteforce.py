def cut_value(x, edges):

    c = 0
    for i, j in edges:
        if x[i-1] != x[j-1]:
            c += 1

    return c


def brute_force(n, edges):
    #going through all the bitstrings
    # storing a maximum value to return the best one via updating it
    best = 0
    best_all = []
    for i in range(2**n):
        x = format(i, '0'+str(n)+'b')
        c = cut_value(x, edges)
        if c > best:
            best = c

    # going through all the bitstrings
    # storing the best value for each bitstring
    for i in range(2**n):
        x = format(i, '0'+str(n)+'b')
        c = cut_value(x, edges)
        if best == c:
            best_all.append(x)

    return best, best_all



#x = "0101"
edges = [(1,2), (2,3), (3,4), (4,1), (1,3)]
#c = cut_value(x, edges)

assert cut_value("0001", edges) == 2, cut_value("0001", edges)
assert cut_value("0101", edges) == 4, cut_value("0101", edges)

n = 4
assert brute_force(n, edges) == (4, ['0101', '1010'])
assert brute_force(3, [(1, 2), (1, 3), (2, 3)]) == (2, ['001', '010', '011', '100', '101', '110'])









