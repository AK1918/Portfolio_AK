X = [2, 3, 4, 5]

A = [1, 0.5, 0.3, 0.2]
B = [0.5, 0.7, 0.2, 0.4]

def fuzzy_union(A, B):
    return [max(A[i], B[i]) for i in range (len(A))]

def fuzzy_intersection(A, B):
    return [min(A[i], B[i]) for i in range (len(A))]

def fuzzy_complement(A):
    return [1 - A[i] for i in range (len(A))]

def fuzzy_diff(A, B):
    return [min(A[i], 1 - B[i]) for i in range (len(A))]

def algeb_sum(A, B):
    return [A[i] + B[i] - (A[i]*B[i]) for i in range (len(A))]

def algeb_pro(A, B):
    return [A[i]*B[i] for i in range (len(A))]

def bounded_sum(A, B):
    return [min(1, A[i] + B[i]) for i in range (len(A))]

def bounded_diff(A, B):
    return [max(0, A[i]- B[i]) for i in range (len(A))]

print("Union", fuzzy_union(A,B))
print("Intersection", fuzzy_intersection(A,B))
print("Complement", fuzzy_complement(A))
print("Difference", fuzzy_diff(A, B))
print("Algebric Sum", algeb_sum(A, B))
print("Algebric Product", algeb_pro(A, B))
print("Bounded Sum", bounded_sum(A, B))
print("Bounded Difference", bounded_diff(A, B))