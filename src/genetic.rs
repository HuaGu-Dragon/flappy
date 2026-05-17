use bevy::prelude::Resource;
use rand::{RngExt, rngs::ThreadRng};

pub const SENSOR_COUNT: usize = 4;
const HIDDEN_LAYERS: [usize; 1] = [8];
const OUTPUT_COUNT: usize = 1;
const ELITE_COUNT: usize = 2;
const TOURNAMENT_SIZE: usize = 5;
const MUTATION_RATE: f32 = 0.12;
const MUTATION_STRENGTH: f32 = 0.35;

#[derive(Resource)]
pub struct TrainingSession {
    generation: u64,
    population: Vec<Individual>,
    last_generation_best_fitness: u64,
    best_ever_fitness: u64,
}

impl Default for TrainingSession {
    fn default() -> Self {
        Self {
            generation: 1,
            population: Vec::new(),
            last_generation_best_fitness: 0,
            best_ever_fitness: 0,
        }
    }
}

impl TrainingSession {
    pub fn reset(&mut self) {
        self.generation = 1;
        self.population.clear();
        self.last_generation_best_fitness = 0;
        self.best_ever_fitness = 0;
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn current_best_fitness(&self) -> u64 {
        self.population
            .iter()
            .map(|individual| individual.fitness)
            .max()
            .unwrap_or(0)
    }

    pub fn last_generation_best_fitness(&self) -> u64 {
        self.last_generation_best_fitness
    }

    pub fn best_ever_fitness(&self) -> u64 {
        self.best_ever_fitness
    }

    pub fn prepare_generation(&mut self, population_size: usize) {
        if self.population.len() == population_size {
            return;
        }

        let mut rng = rand::rng();
        self.population = (0..population_size)
            .map(|_| Individual::new(NeuralNetwork::random(&mut rng)))
            .collect();
    }

    pub fn population(&self) -> impl Iterator<Item = (usize, &NeuralNetwork)> {
        self.population
            .iter()
            .enumerate()
            .map(|(index, individual)| (index, &individual.network))
    }

    pub fn record_fitness(&mut self, index: usize, fitness: u64) {
        if let Some(individual) = self.population.get_mut(index) {
            individual.fitness = individual.fitness.max(fitness);
            self.best_ever_fitness = self.best_ever_fitness.max(individual.fitness);
        }
    }

    pub fn evolve_next_generation(&mut self, population_size: usize) {
        self.prepare_generation(population_size);
        self.population
            .sort_by(|left, right| right.fitness.cmp(&left.fitness));
        self.last_generation_best_fitness = self
            .population
            .first()
            .map(|individual| individual.fitness)
            .unwrap_or(0);
        self.best_ever_fitness = self
            .best_ever_fitness
            .max(self.last_generation_best_fitness);

        let parents = self.population.clone();
        let mut rng = rand::rng();
        let elite_count = ELITE_COUNT.min(population_size).min(parents.len());
        let mut next_population = parents
            .iter()
            .take(elite_count)
            .map(|individual| Individual::new(individual.network.clone()))
            .collect::<Vec<_>>();

        while next_population.len() < population_size {
            let parent_a = tournament_select(&parents, &mut rng);
            let parent_b = tournament_select(&parents, &mut rng);
            let mut child = parent_a.network.crossover(&parent_b.network, &mut rng);
            child.mutate(&mut rng);
            next_population.push(Individual::new(child));
        }

        self.population = next_population;
        self.generation += 1;
    }
}

#[derive(Clone)]
struct Individual {
    network: NeuralNetwork,
    fitness: u64,
}

impl Individual {
    fn new(network: NeuralNetwork) -> Self {
        Self {
            network,
            fitness: 0,
        }
    }
}

#[derive(Clone)]
pub struct NeuralNetwork {
    layers: Vec<Layer>,
}

impl NeuralNetwork {
    fn random(rng: &mut ThreadRng) -> Self {
        let mut layer_sizes = Vec::with_capacity(HIDDEN_LAYERS.len() + 2);
        layer_sizes.push(SENSOR_COUNT);
        layer_sizes.extend(HIDDEN_LAYERS);
        layer_sizes.push(OUTPUT_COUNT);

        Self {
            layers: layer_sizes
                .windows(2)
                .map(|sizes| Layer::random(sizes[0], sizes[1], rng))
                .collect(),
        }
    }

    pub fn activate(&self, inputs: [f32; SENSOR_COUNT]) -> f32 {
        let mut values = inputs.to_vec();
        for (index, layer) in self.layers.iter().enumerate() {
            values = layer.activate(&values);
            if index == self.layers.len() - 1 {
                values.iter_mut().for_each(|value| *value = sigmoid(*value));
            }
        }
        values.first().copied().unwrap_or_default()
    }

    fn crossover(&self, other: &Self, rng: &mut ThreadRng) -> Self {
        let layers = self
            .layers
            .iter()
            .zip(other.layers.iter())
            .map(|(left, right)| left.crossover(right, rng))
            .collect();

        Self { layers }
    }

    fn mutate(&mut self, rng: &mut ThreadRng) {
        for layer in &mut self.layers {
            layer.mutate(rng);
        }
    }
}

#[derive(Clone)]
struct Layer {
    neurons: Vec<Neuron>,
}

impl Layer {
    fn random(input_count: usize, neuron_count: usize, rng: &mut ThreadRng) -> Self {
        Self {
            neurons: (0..neuron_count)
                .map(|_| Neuron::random(input_count, rng))
                .collect(),
        }
    }

    fn activate(&self, inputs: &[f32]) -> Vec<f32> {
        self.neurons
            .iter()
            .map(|neuron| neuron.activate(inputs))
            .collect()
    }

    fn crossover(&self, other: &Self, rng: &mut ThreadRng) -> Self {
        let neurons = self
            .neurons
            .iter()
            .zip(other.neurons.iter())
            .map(|(left, right)| left.crossover(right, rng))
            .collect();

        Self { neurons }
    }

    fn mutate(&mut self, rng: &mut ThreadRng) {
        for neuron in &mut self.neurons {
            neuron.mutate(rng);
        }
    }
}

#[derive(Clone)]
struct Neuron {
    weights: Vec<f32>,
    bias: f32,
}

impl Neuron {
    fn random(input_count: usize, rng: &mut ThreadRng) -> Self {
        Self {
            weights: (0..input_count)
                .map(|_| rng.random_range(-1.0..1.0))
                .collect(),
            bias: rng.random_range(-1.0..1.0),
        }
    }

    fn activate(&self, inputs: &[f32]) -> f32 {
        let weighted_sum = self
            .weights
            .iter()
            .zip(inputs.iter())
            .map(|(weight, input)| weight * input)
            .sum::<f32>()
            + self.bias;

        weighted_sum.tanh()
    }

    fn crossover(&self, other: &Self, rng: &mut ThreadRng) -> Self {
        let weights = self
            .weights
            .iter()
            .zip(other.weights.iter())
            .map(|(left, right)| choose_gene(*left, *right, rng))
            .collect();

        Self {
            weights,
            bias: choose_gene(self.bias, other.bias, rng),
        }
    }

    fn mutate(&mut self, rng: &mut ThreadRng) {
        for weight in &mut self.weights {
            mutate_gene(weight, rng);
        }
        mutate_gene(&mut self.bias, rng);
    }
}

fn tournament_select<'a>(population: &'a [Individual], rng: &mut ThreadRng) -> &'a Individual {
    let mut best_index = rng.random_range(0..population.len());

    for _ in 1..TOURNAMENT_SIZE {
        let candidate_index = rng.random_range(0..population.len());
        if population[candidate_index].fitness > population[best_index].fitness {
            best_index = candidate_index;
        }
    }

    &population[best_index]
}

fn choose_gene(left: f32, right: f32, rng: &mut ThreadRng) -> f32 {
    if rng.random_range(0.0..1.0) < 0.5 {
        left
    } else {
        right
    }
}

fn mutate_gene(gene: &mut f32, rng: &mut ThreadRng) {
    if rng.random_range(0.0..1.0) >= MUTATION_RATE {
        return;
    }

    *gene = (*gene + rng.random_range(-MUTATION_STRENGTH..MUTATION_STRENGTH)).clamp(-3.0, 3.0);
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}
