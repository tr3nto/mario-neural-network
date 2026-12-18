import numpy as np
import cv2
import random
import math
import os
import time
from gym_mario import FRAME_SHAPE, tile, init_worker, play_games
import multiprocessing

class Element:
    def __init__(self, number_of_inputs, number_of_neurons):
        self.input = 0 ##initial input is nothing, after each step we will start generating inputs

        ## Create weights and biases for neurnal net
        self.weights = (0.10 * np.random.randn(number_of_inputs, 18))
        self.biases = np.zeros((1,18))

        # print(len(self.weights))

        self.hidden_layer_weights = (0.10 * np.random.randn(18, number_of_neurons)) ##hidden layer of 18 neurons
        self.output_biases = np.zeros((1, number_of_neurons))
        
        # print(len(self.hidden_layer_weights))

        self.fitness = 0

    def forward(self,inputs, weights, biases):
        self.output = np.dot(inputs, weights) + biases

    def activation_ReLU(self, inputs):
        self.output =  np.maximum(0, inputs) ## we don't want any values that are negative, return the values as 0 if negative.
    
    def generate_game_input(self):
        self.input = np.argmax(self.output) ##look at the index position of the highest number
        # print(grid)

    def think(self, obstacle_grid): ## FEED obstacle grid to the neural network. Generate the next button press.
        self.forward(obstacle_grid.flatten(), self.weights, self.biases)
        self.activation_ReLU(self.output)
        self.forward(self.output, self.hidden_layer_weights, self.output_biases)
        # print(self.output)
        self.generate_game_input()

    def measure_fitness(self, reward):
        self.fitness += reward

    def breed(self, partner):
        child = Element(208,12)

        for i in range(len(self.weights)):
            for j in range(len(self.weights[i])):
                if random.choice([0, 1]):
                    child.weights[i][j] = partner.weights[i][j]
                else:
                    child.weights[i][j] = self.weights[i][j]

        for i in range(len(self.biases)):
            for j in range(len(self.biases[i])):
                if random.choice([0, 1]):
                    child.biases[i][j] = partner.biases[i][j]
                else:
                    child.biases[i][j] = self.biases[i][j]

        for i in range(len(self.hidden_layer_weights)):
            for j in range(len(self.hidden_layer_weights[i])):
                if random.choice([0, 1]):
                    child.hidden_layer_weights[i][j] = partner.hidden_layer_weights[i][j]
                else:
                    child.hidden_layer_weights[i][j] = self.hidden_layer_weights[i][j]

        for i in range(len(self.output_biases)):
            for j in range(len(self.output_biases[i])):
                if random.choice([0, 1]):
                    child.output_biases[i][j] = partner.output_biases[i][j]
                else:
                    child.output_biases[i][j] = self.output_biases[i][j]
        
        return child
            
    

def create_population(n):
    elements = []
    for _ in range(n):
        elements.append(Element(208, 12)) ##mario grid is len 208 ## 18 NEURONS for first hidden layer
    return elements

def clone_network(e):
    child = Element(208,12)
    child.weights = e.weights.copy()
    child.biases = e.biases.copy()
    child.hidden_layer_weights = e.hidden_layer_weights.copy()
    child.output_biases = e.output_biases.copy()
    return child

def generate_mating_pool(elements):
    mating_pool = []
    for e in elements:
        n = math.floor(e.fitness / 10)
        for _ in range(n):
            mating_pool.append(e)

    if not mating_pool: ## nobody scored 10 or more, so give everyone an equal chance
        mating_pool = list(elements)

    print(len(mating_pool))
    return mating_pool

def breed_new_pop(n, mating_pool, population):
    n_of_elites = int(n / 15)

    elites = sorted(population, key = lambda e: e.fitness, reverse = True)[:n_of_elites]
    new_population = [clone_network(e) for e in elites]

    for _ in range(n - n_of_elites):
        parent_a = random.choice(mating_pool)
        parent_b = random.choice(mating_pool)
        child = parent_a.breed(parent_b)
        new_population.append(child)
    
    return new_population, n_of_elites

def mutate_population(population, n_of_elites):
    for e in population[n_of_elites:]:
        for i in range(len(e.weights)):
            for j in range(len(e.weights[i])):
                if random.random() < 0.1:
                    e.weights[i][j] += random.uniform(-0.08, 0.08)

        for i in range(len(e.biases)):
            for j in range(len(e.biases[i])):
                if random.random() < 0.1:
                    e.biases[i][j] += random.uniform(-0.08, 0.08)

        for i in range(len(e.hidden_layer_weights)):
            for j in range(len(e.hidden_layer_weights[i])):
                if random.random() < 0.1:
                    e.hidden_layer_weights[i][j] += random.uniform(-0.05, 0.05)

        for i in range(len(e.output_biases)):
            for j in range(len(e.output_biases[i])):
                if random.random() < 0.1:
                    e.output_biases[i][j] += random.uniform(-0.05, 0.05)
    
def train(pool, workers, elements, frames, live_fitness, show_all_games, steps, gen_count, fitness_history):
    live_fitness[:] = 0

    ## split the population into one group per worker, each group plays its games side by side
    groups = np.array_split(np.arange(len(elements)), workers)
    tasks = [(int(g[0]), [elements[i] for i in g], steps, show_all_games) for g in groups]
    job = pool.map_async(play_games, tasks, chunksize=1)

    cols = math.ceil(math.sqrt(len(elements)))
    while show_all_games and not job.ready():
        leader_idx = int(np.argmax(live_fitness))
        render_with_feature(list(frames), cols, frames[leader_idx], fitness_history, gen_count)
        job.wait(0.05)

    scores = [score for group in job.get() for score in group]
    for e, score in zip(elements, scores):
        e.fitness = score

def draw_fitness_graph(history, w, h):
    graph = np.full((h, w, 3), 30, dtype=np.uint8)
    cv2.putText(graph, "best fitness:",(15,28),cv2.FONT_HERSHEY_SIMPLEX, 1, (200,200,200),1,cv2.LINE_AA)
    if len(history) < 2:
        return graph
    low, high = min(history), max(history)
    span = (high - low) or 1
    pad = 40
    pts = []
    for i, f in enumerate(history):
        x = pad + int(i / (len(history) - 1) * (w - 2 * pad))
        y = (h - pad) - int((f - low) / span * (h - 2 * pad))
        pts.append((x, y))
    for a,b in zip(pts, pts[1:]):
        cv2.line(graph, a, b, (0,255,0), 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(graph,p,3,(0,255,0), -1)
    cv2.putText(graph,f"latest: {int(history[-1])}", (15,h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1, cv2.LINE_AA)
    return graph

def render_with_feature(frames, cols, featured_frame, fitness_history, gen_count):
    grid = tile(frames, cols=cols)
    gh, gw, _ = grid.shape

    panel_h = gh // 2
    panel_w = int(panel_h * (256 / 240))

    featured = cv2.resize(featured_frame, (panel_w, panel_h), interpolation=cv2.INTER_NEAREST)
    graph = draw_fitness_graph(fitness_history, panel_w, panel_h)

    right_col = np.vstack([featured, graph])
    if right_col.shape[0] != gh:
        right_col = cv2.resize(right_col, (panel_w, gh))
    screen = np.hstack([grid, right_col])
    screen = cv2.cvtColor(screen, cv2.COLOR_RGB2BGR)
    cv2.putText(screen, f"GEN {gen_count}", (10, gh - 15), cv2.FONT_HERSHEY_SIMPLEX, 10, (0, 0, 0),20, cv2.LINE_AA)
    cv2.imshow('Like and Subscribe', screen)
    cv2.waitKey(1)

def save_best(elements):
    best = max(elements, key=lambda e: e.fitness)
    np.savez("best_neural_network", weights=best.weights, biases = best.biases, hidden_layer_weights = best.hidden_layer_weights, output_biases = best.output_biases, fitness = best.fitness)
    print("saved best fitness")

def save_population(elements):
    np.savez("last_population",
             weights=np.array([e.weights for e in elements]),
             biases=np.array([e.biases for e in elements]),
             hidden_layer_weights=np.array([e.hidden_layer_weights for e in elements]),
             output_biases=np.array([e.output_biases for e in elements]),
             fitness=np.array([e.fitness for e in elements]))
    print("saved last population")

def load_population(path="last_population.npz"):
    data = np.load(path)
    weights = data["weights"]
    biases = data["biases"]
    hidden_layer_weights = data["hidden_layer_weights"]
    output_biases = data["output_biases"]

    elements = []
    for i in range(len(weights)):
        e = Element(208, 12)
        e.weights = weights[i]
        e.biases = biases[i]
        e.hidden_layer_weights = hidden_layer_weights[i]
        e.output_biases = output_biases[i]
        e.fitness = 0
        elements.append(e)
    return elements

def load_top_from_population(path="last_population.npz"):
    data = np.load(path)
    fitness = data["fitness"]
    idx = int(np.argmax(fitness))

    e = Element(208,12)
    e.weights = data["weights"][idx]
    e.biases = data["biases"][idx]
    e.hidden_layer_weights = data["hidden_layer_weights"][idx]
    e.output_biases = data["output_biases"][idx]
    e.fitness = 0
    return e

def main():
    steps = 2000
    n = 100
    show_all_games = True
    gen_count = 0
    fitness_history = []
    elements = create_population(n)
    # elements = [load_top_from_population()]
    #elements = load_population()
    start_time = time.time()
    duration = 24 * 60 * 60

    ## one process per CPU thread, leaving one free to draw the window
    workers = max(1, min(len(elements), (os.cpu_count() or 2) - 1))

    ## memory shared with the workers: they write game screens and scores, we read them to draw
    frame_buffer = multiprocessing.RawArray("B", len(elements) * math.prod(FRAME_SHAPE))
    fitness_buffer = multiprocessing.RawArray("d", len(elements))
    frames = np.frombuffer(frame_buffer, dtype=np.uint8).reshape(-1, *FRAME_SHAPE)
    live_fitness = np.frombuffer(fitness_buffer)

    with multiprocessing.Pool(workers, initializer=init_worker, initargs=(frame_buffer, fitness_buffer)) as pool:
        while time.time() - start_time < duration:
            gen_start = time.time()
            train(pool, workers, elements, frames, live_fitness, show_all_games, steps, gen_count, fitness_history)
            best = max(e.fitness for e in elements)
            fitness_history.append(best)
            print(f"gen: {gen_count} | best fitness: {best} | {time.time() - gen_start:.1f}s")

            if (gen_count + 1) % 10 == 0: ## save before breeding, while the fitness scores still exist
                save_best(elements)
                save_population(elements)

            mating_pool = generate_mating_pool(elements)
            elements, n_of_elites = breed_new_pop(n, mating_pool, elements)
            mutate_population(elements, n_of_elites)
            gen_count += 1

    cv2.destroyAllWindows()


if __name__ == "__main__": ## worker processes import this file, so training only starts when run directly
    main()
