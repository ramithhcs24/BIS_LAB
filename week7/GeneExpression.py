
import numpy as np
import random
import matplotlib.pyplot as plt
import os
print("Ramith H 1WN24CS222")
# ==========================================
# 1. INITIALIZATION
# ==========================================

random.seed(42)
np.random.seed(42)

POP_SIZE = 40
GENERATIONS = 60
GENE_LENGTH = 15

# Create output folder
os.makedirs("MFGP_Results", exist_ok=True)

print("MULTIFORM GENETIC PROGRAMMING")
print("======================================")

# ==========================================
# 2. DATASET GENERATION
# ==========================================

def target_function(x):
    return x**3 - 2*x**2 + x + 3

x = np.linspace(-2, 2, 150)

y = target_function(x) + np.random.normal(
    0, 0.15, len(x)
)

indices = np.random.permutation(len(x))
split = int(0.8 * len(x))

train_idx = indices[:split]
test_idx = indices[split:]

X_train, Y_train = x[train_idx], y[train_idx]
X_test, Y_test = x[test_idx], y[test_idx]

# ==========================================
# 3. COMMON FUNCTIONS
# ==========================================

FUNCTIONS = ["+", "-", "*", "/"]
TERMINALS = ["x", -2.0, -1.0, 0.0, 1.0, 2.0]

def random_terminal():
    return random.choice(TERMINALS)


def random_tree(depth):

    if depth == 0 or random.random() < 0.3:
        return random_terminal()

    op = random.choice(FUNCTIONS)

    return (
        op,
        random_tree(depth - 1),
        random_tree(depth - 1)
    )


def evaluate(tree, values):

    if not isinstance(tree, tuple):

        if tree == "x":
            return values

        return np.full_like(values, float(tree))

    op, left, right = tree

    a = evaluate(left, values)
    b = evaluate(right, values)

    with np.errstate(all="ignore"):

        if op == "+":
            result = a + b

        elif op == "-":
            result = a - b

        elif op == "*":
            result = a * b

        else:
            result = np.where(
                np.abs(b) < 1e-6,
                1.0,
                a / np.where(
                    np.abs(b) < 1e-6, 1.0, b
                )
            )

    return np.nan_to_num(
        np.clip(result, -1e6, 1e6),
        nan=1e6,
        posinf=1e6,
        neginf=-1e6
    )


def fitness(tree):

    prediction = evaluate(tree, X_train)

    return np.mean((Y_train - prediction) ** 2)


# ==========================================
# 4. TREE-BASED GENETIC PROGRAMMING
# ==========================================

def get_paths(tree, path=()):

    result = [path]

    if isinstance(tree, tuple):

        result += get_paths(
            tree[1], path + (1,)
        )

        result += get_paths(
            tree[2], path + (2,)
        )

    return result


def get_subtree(tree, path):

    for p in path:
        tree = tree[p]

    return tree


def replace_subtree(tree, path, new_subtree):

    if not path:
        return new_subtree

    op, left, right = tree

    if path[0] == 1:

        left = replace_subtree(
            left, path[1:], new_subtree
        )

    else:

        right = replace_subtree(
            right, path[1:], new_subtree
        )

    return (op, left, right)


def gp_crossover(parent1, parent2):

    p1 = random.choice(get_paths(parent1))
    p2 = random.choice(get_paths(parent2))

    subtree = get_subtree(parent2, p2)

    return replace_subtree(
        parent1, p1, subtree
    )


def gp_mutation(tree):

    path = random.choice(get_paths(tree))

    new_subtree = random_tree(2)

    return replace_subtree(
        tree, path, new_subtree
    )


def initialize_gp(size):

    return [
        random_tree(3)
        for _ in range(size)
    ]


def tournament_gp(population, k=3):

    candidates = random.sample(population, k)

    return min(candidates, key=fitness)


def evolve_gp(population, offspring_count):

    candidates = sorted(
        population, key=fitness
    )[:2]

    for _ in range(offspring_count):

        p1 = tournament_gp(population)
        p2 = tournament_gp(population)

        if random.random() < 0.8:
            child = gp_crossover(p1, p2)
        else:
            child = p1

        if random.random() < 0.25:
            child = gp_mutation(child)

        candidates.append(child)

    return sorted(
        candidates, key=fitness
    )[:POP_SIZE]


# ==========================================
# 5. GENE EXPRESSION PROGRAMMING
# ==========================================

def create_gene():

    gene = []

    def build(depth):

        if depth == 0 or random.random() < 0.3:

            gene.append(random_terminal())

        else:

            gene.append(random.choice(FUNCTIONS))

            build(depth - 1)
            build(depth - 1)

    build(3)

    while len(gene) < GENE_LENGTH:
        gene.append(random_terminal())

    return gene[:GENE_LENGTH]


def decode_gene(gene):

    position = [0]

    def build():

        if position[0] >= len(gene):
            return 0.0

        token = gene[position[0]]
        position[0] += 1

        if token in FUNCTIONS:

            left = build()
            right = build()

            return (token, left, right)

        return token

    return build()


def initialize_gep(size):

    return [
        create_gene()
        for _ in range(size)
    ]


def gep_fitness(gene):

    tree = decode_gene(gene)

    return fitness(tree)


def tournament_gep(population, k=3):

    candidates = random.sample(population, k)

    return min(candidates, key=gep_fitness)


def gep_crossover(p1, p2):

    point = random.randint(1, GENE_LENGTH - 1)

    return p1[:point] + p2[point:]


def gep_mutation(gene):

    child = gene.copy()

    position = random.randrange(GENE_LENGTH)

    if random.random() < 0.5:

        child[position] = random.choice(FUNCTIONS)

    else:

        child[position] = random_terminal()

    return child


def evolve_gep(population, offspring_count):

    candidates = sorted(
        population, key=gep_fitness
    )[:2]

    for _ in range(offspring_count):

        p1 = tournament_gep(population)
        p2 = tournament_gep(population)

        if random.random() < 0.8:

            child = gep_crossover(p1, p2)

        else:

            child = p1.copy()

        if random.random() < 0.25:

            child = gep_mutation(child)

        candidates.append(child)

    return sorted(
        candidates, key=gep_fitness
    )[:POP_SIZE]


# ==========================================
# 6. KNOWLEDGE TRANSFER
# ==========================================

def tree_to_gene(tree):

    result = []

    def preorder(node):

        result.append(node)

        if isinstance(node, tuple):

            preorder(node[1])
            preorder(node[2])

    preorder(tree)

    while len(result) < GENE_LENGTH:

        result.append(random_terminal())

    return result[:GENE_LENGTH]


def transfer_knowledge(
    gp_population, gep_population
):

    # Transfer best GP solution into GEP

    best_gp = min(
        gp_population, key=fitness
    )

    worst_gep_index = max(
        range(len(gep_population)),
        key=lambda i: gep_fitness(gep_population[i])
    )

    gep_population[worst_gep_index] = (
        tree_to_gene(best_gp)
    )

    # Transfer best GEP solution into GP

    best_gep = min(
        gep_population, key=gep_fitness
    )

    worst_gp_index = max(
        range(len(gp_population)),
        key=lambda i: fitness(gp_population[i])
    )

    gp_population[worst_gp_index] = (
        decode_gene(best_gep)
    )

    return gp_population, gep_population


# ==========================================
# 7. MULTIFORM EVOLUTION PROCESS
# ==========================================

gp_population = initialize_gp(POP_SIZE)

gep_population = initialize_gep(POP_SIZE)

gp_history = []
gep_history = []
combined_history = []

previous_gp = min(
    map(fitness, gp_population)
)

previous_gep = min(
    map(gep_fitness, gep_population)
)

print("\nStarting Evolution...\n")

for generation in range(GENERATIONS):

    current_gp = min(
        map(fitness, gp_population)
    )

    current_gep = min(
        map(gep_fitness, gep_population)
    )

    # Adaptive resource allocation

    improvement_gp = max(
        0, previous_gp - current_gp
    )

    improvement_gep = max(
        0, previous_gep - current_gep
    )

    weight_gp = improvement_gp + 1e-6
    weight_gep = improvement_gep + 1e-6

    gp_budget = int(
        80 * weight_gp /
        (weight_gp + weight_gep)
    )

    gp_budget = max(
        20, min(60, gp_budget)
    )

    gep_budget = 80 - gp_budget

    # Evolve both populations

    gp_population = evolve_gp(
        gp_population, gp_budget
    )

    gep_population = evolve_gep(
        gep_population, gep_budget
    )

    # Knowledge transfer every five generations

    if (generation + 1) % 5 == 0:

        gp_population, gep_population = (
            transfer_knowledge(
                gp_population,
                gep_population
            )
        )

    # Calculate fitness

    best_gp = min(
        map(fitness, gp_population)
    )

    best_gep = min(
        map(gep_fitness, gep_population)
    )

    previous_gp = best_gp
    previous_gep = best_gep

    best_combined = min(
        best_gp, best_gep
    )

    gp_history.append(best_gp)
    gep_history.append(best_gep)
    combined_history.append(best_combined)

    # Display progress

    if (generation + 1) % 10 == 0:

        print(
            f"Generation {generation + 1:02d} | "
            f"GP MSE: {best_gp:.5f} | "
            f"GEP MSE: {best_gep:.5f}"
        )


# ==========================================
# 8. FINAL BEST SOLUTION
# ==========================================

best_gp = min(
    gp_population, key=fitness
)

best_gep = min(
    gep_population, key=gep_fitness
)

if fitness(best_gp) <= gep_fitness(best_gep):

    best_tree = best_gp
    model_name = "Tree-based Genetic Programming"

else:

    best_tree = decode_gene(best_gep)
    model_name = "Gene Expression Programming"


# ==========================================
# 9. MODEL EVALUATION
# ==========================================

test_prediction = evaluate(
    best_tree, X_test
)

mse = np.mean(
    (Y_test - test_prediction) ** 2
)

rmse = np.sqrt(mse)

ss_total = np.sum(
    (Y_test - np.mean(Y_test)) ** 2
)

r2 = 1 - (
    np.sum((Y_test - test_prediction) ** 2)
    / ss_total
)


def expression_string(tree):

    if not isinstance(tree, tuple):
        return str(tree)

    op, left, right = tree

    return (
        "(" + expression_string(left)
        + " " + op + " "
        + expression_string(right) + ")"
    )


# ==========================================
# 10. DISPLAY RESULTS
# ==========================================

print("\n======================================")
print("FINAL OPTIMIZATION RESULTS")
print("======================================")

print("Best Representation:", model_name)

print("\nBest Mathematical Expression:")

print(expression_string(best_tree))

print("\nTEST DATASET PERFORMANCE")
print("--------------------------------------")

print(f"Mean Squared Error (MSE): {mse:.5f}")

print(f"Root Mean Squared Error (RMSE): {rmse:.5f}")

print(f"R-squared Score: {r2:.4f}")

print("\nRESULT SUMMARY")
print("--------------------------------------")

print(
    "The algorithm successfully evolved "
    "mathematical expressions."
)

print(
    "The best expression was evaluated "
    "using unseen test data."
)

print(
    "Lower MSE and RMSE indicate better "
    "prediction performance."
)

print(
    "\nOptimization completed successfully!"
)


# ==========================================
# 11. GRAPH 1 - FITNESS CONVERGENCE
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    gp_history,
    label="Tree-based GP",
    linewidth=2
)

plt.plot(
    gep_history,
    label="GEP",
    linewidth=2
)

plt.plot(
    combined_history,
    label="Best Multiform Fitness",
    linestyle="--",
    linewidth=2
)

plt.xlabel("Generation")

plt.ylabel("Best Training MSE")

plt.title(
    "Fitness Convergence of Multiform Genetic Programming"
)

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "MFGP_Results/fitness_convergence.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ==========================================
# 12. GRAPH 2 - ACTUAL VS PREDICTED
# ==========================================

sort_idx = np.argsort(X_test)

plt.figure(figsize=(9, 5))

plt.scatter(
    X_test,
    Y_test,
    label="Actual Values",
    color="blue",
    alpha=0.65
)

plt.plot(
    X_test[sort_idx],
    test_prediction[sort_idx],
    label="Predicted Values",
    color="red",
    linewidth=2
)

plt.xlabel("Input X")

plt.ylabel("Output Y")

plt.title(
    "Actual vs Predicted Values using MFGP"
)

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "MFGP_Results/actual_vs_predicted.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ==========================================
# 13. SAVE RESULTS
# ==========================================

with open(
    "MFGP_Results/results.txt",
    "w"
) as file:

    file.write("MULTIFORM GENETIC PROGRAMMING RESULTS\n")
    file.write("=====================================\n")

    file.write(
        f"Best Representation: {model_name}\n"
    )

    file.write(
        f"Best Expression: {expression_string(best_tree)}\n"
    )

    file.write(f"MSE: {mse:.5f}\n")
    file.write(f"RMSE: {rmse:.5f}\n")
    file.write(f"R2 Score: {r2:.4f}\n")

print("\nFILES SAVED SUCCESSFULLY!")
print("--------------------------------------")
print("MFGP_Results/")
print("  |-- fitness_convergence.png")
print("  |-- actual_vs_predicted.png")
print("  |-- results.txt")
