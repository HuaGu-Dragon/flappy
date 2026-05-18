use bevy::prelude::Resource;
use rand::{RngExt, rngs::ThreadRng};
use serde::{Deserialize, Serialize};
use std::fs;

pub const SENSOR_COUNT: usize = 4;
const BEST_BRAIN_PATH: &str = "best_brain.json";
const HIDDEN_LAYERS: [usize; 1] = [8];
const OUTPUT_COUNT: usize = 1;
const ELITE_COUNT: usize = 2;
const TOURNAMENT_SIZE: usize = 3;
const PARENT_POOL_RATE: f32 = 0.50;
const ELITE_MUTANT_RATE: f32 = 0.30;
const MUTATION_RATE: f32 = 0.06;
const MUTATION_STRENGTH: f32 = 0.14;
const MUTATION_RESET_RATE: f32 = 0.005;
const RANDOM_IMMIGRANT_RATE: f32 = 0.02;
const STAGNATION_BOOST_AFTER: u64 = 12;
const STAGNATION_MUTATION_MULTIPLIER: f32 = 1.7;
const GENE_MIN: f32 = -3.0;
const GENE_MAX: f32 = 3.0;

#[derive(Resource)]
pub struct TrainingSession {
    generation: u64,
    population: Vec<Individual>,
    last_generation_best_fitness: u64,
    best_ever_fitness: u64,
    best_ever_network: Option<NeuralNetwork>,
    stagnant_generations: u64,
}

impl Default for TrainingSession {
    fn default() -> Self {
        let saved_best = load_saved_best();
        Self {
            generation: 1,
            population: Vec::new(),
            last_generation_best_fitness: 0,
            best_ever_fitness: saved_best.as_ref().map(|saved| saved.fitness).unwrap_or(0),
            best_ever_network: saved_best.map(|saved| saved.network),
            stagnant_generations: 0,
        }
    }
}

impl TrainingSession {
    pub fn reset(&mut self) {
        self.generation = 1;
        self.population.clear();
        self.last_generation_best_fitness = 0;
        self.stagnant_generations = 0;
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

    pub fn best_network(&self) -> Option<&NeuralNetwork> {
        self.best_ever_network.as_ref()
    }

    pub fn prepare_generation(&mut self, population_size: usize) {
        if self.population.len() == population_size {
            return;
        }

        let mut rng = rand::rng();
        self.population = Vec::with_capacity(population_size);
        self.population.push(Individual::new(
            self.best_ever_network
                .clone()
                .unwrap_or_else(NeuralNetwork::gap_follower),
        ));

        let seed_mutation = MutationConfig {
            rate: 0.35,
            strength: 0.12,
            reset_rate: 0.0,
        };
        let seeded_count = (population_size / 5).max(1);
        for _ in 1..seeded_count {
            let mut network = self
                .best_ever_network
                .clone()
                .unwrap_or_else(NeuralNetwork::gap_follower);
            network.mutate(&seed_mutation, &mut rng);
            self.population.push(Individual::new(network));
        }

        self.population.extend(
            (self.population.len()..population_size)
                .map(|_| Individual::new(NeuralNetwork::random(&mut rng))),
        );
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
            if individual.fitness > self.best_ever_fitness {
                self.best_ever_fitness = individual.fitness;
                self.best_ever_network = Some(individual.network.clone());
                save_best_network(individual.fitness, &individual.network);
            }
        }
    }

    pub fn evolve_next_generation(&mut self, population_size: usize) {
        self.prepare_generation(population_size);
        self.population
            .sort_by_key(|right| std::cmp::Reverse(right.fitness));
        self.last_generation_best_fitness = self
            .population
            .first()
            .map(|individual| individual.fitness)
            .unwrap_or(0);
        if self.last_generation_best_fitness > self.best_ever_fitness {
            self.best_ever_fitness = self.last_generation_best_fitness;
            self.stagnant_generations = 0;
        } else {
            self.stagnant_generations += 1;
        }

        let parents = self.population.clone();
        let mut rng = rand::rng();
        let mutation = MutationConfig::from_stagnation(self.stagnant_generations);
        let elite_count = ELITE_COUNT.min(population_size).min(parents.len());
        let parent_pool_size = ((parents.len() as f32 * PARENT_POOL_RATE).ceil() as usize)
            .clamp(elite_count.max(1), parents.len());
        let parent_pool = &parents[..parent_pool_size];
        let elite_mutant_count = ((population_size as f32 * ELITE_MUTANT_RATE).round() as usize)
            .min(population_size.saturating_sub(elite_count));
        let immigrant_count = ((population_size as f32 * RANDOM_IMMIGRANT_RATE).round() as usize)
            .min(population_size.saturating_sub(elite_count + elite_mutant_count));
        let mut next_population = parents
            .iter()
            .take(elite_count)
            .map(|individual| Individual::new(individual.network.clone()))
            .collect::<Vec<_>>();

        while next_population.len() < elite_count + elite_mutant_count {
            let elite = &parents[rng.random_range(0..elite_count)];
            let mut child = elite.network.clone();
            child.mutate(&mutation, &mut rng);
            next_population.push(Individual::new(child));
        }

        while next_population.len() + immigrant_count < population_size {
            let parent_a = tournament_select(parent_pool, &mut rng);
            let mut child = if rng.random_range(0.0..1.0) < 0.25 {
                parent_a.network.clone()
            } else {
                let parent_b = tournament_select(parent_pool, &mut rng);
                parent_a.network.crossover(&parent_b.network, &mut rng)
            };
            child.mutate(&mutation, &mut rng);
            next_population.push(Individual::new(child));
        }

        while next_population.len() < population_size {
            next_population.push(Individual::new(NeuralNetwork::random(&mut rng)));
        }

        self.population = next_population;
        self.generation += 1;
    }
}

#[derive(Clone, Copy)]
struct MutationConfig {
    rate: f32,
    strength: f32,
    reset_rate: f32,
}

impl MutationConfig {
    fn from_stagnation(stagnant_generations: u64) -> Self {
        let multiplier = if stagnant_generations >= STAGNATION_BOOST_AFTER {
            STAGNATION_MUTATION_MULTIPLIER
        } else {
            1.0
        };

        Self {
            rate: (MUTATION_RATE * multiplier).min(0.5),
            strength: MUTATION_STRENGTH * multiplier,
            reset_rate: (MUTATION_RESET_RATE * multiplier).min(0.15),
        }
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

#[derive(Clone, Serialize, Deserialize)]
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

    fn gap_follower() -> Self {
        let hidden = Layer {
            neurons: vec![
                Neuron::new(vec![-2.4, -0.5, 0.0, 2.4], 0.0),
                Neuron::new(vec![2.4, 0.2, 0.0, -2.4], 0.0),
                Neuron::new(vec![0.0, -1.2, 0.0, 0.0], 0.0),
                Neuron::new(vec![0.0, 0.0, -1.0, 0.0], 0.35),
                Neuron::new(vec![-1.2, -0.2, 0.0, 1.2], -0.3),
                Neuron::new(vec![1.2, 0.0, 0.0, -1.2], -0.3),
                Neuron::new(vec![0.0, 0.0, 0.0, 0.0], 0.0),
                Neuron::new(vec![0.0, 0.0, 0.0, 0.0], 0.0),
            ],
        };
        let output = Layer {
            neurons: vec![Neuron::new(
                vec![2.2, -1.6, 0.8, 0.2, 1.0, -0.7, 0.0, 0.0],
                -0.15,
            )],
        };

        Self {
            layers: vec![hidden, output],
        }
    }

    pub fn activate(&self, inputs: [f32; SENSOR_COUNT]) -> f32 {
        let mut values = inputs.to_vec();
        for (index, layer) in self.layers.iter().enumerate() {
            if index == self.layers.len() - 1 {
                values = layer.activate_output(&values);
            } else {
                values = layer.activate_hidden(&values);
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

    fn mutate(&mut self, mutation: &MutationConfig, rng: &mut ThreadRng) {
        for layer in &mut self.layers {
            layer.mutate(mutation, rng);
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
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

    fn activate_hidden(&self, inputs: &[f32]) -> Vec<f32> {
        self.neurons
            .iter()
            .map(|neuron| neuron.weighted_sum(inputs).tanh())
            .collect()
    }

    fn activate_output(&self, inputs: &[f32]) -> Vec<f32> {
        self.neurons
            .iter()
            .map(|neuron| sigmoid(neuron.weighted_sum(inputs)))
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

    fn mutate(&mut self, mutation: &MutationConfig, rng: &mut ThreadRng) {
        for neuron in &mut self.neurons {
            neuron.mutate(mutation, rng);
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
struct Neuron {
    weights: Vec<f32>,
    bias: f32,
}

impl Neuron {
    fn new(weights: Vec<f32>, bias: f32) -> Self {
        Self { weights, bias }
    }

    fn random(input_count: usize, rng: &mut ThreadRng) -> Self {
        Self {
            weights: (0..input_count)
                .map(|_| rng.random_range(-1.0..1.0))
                .collect(),
            bias: rng.random_range(-1.0..1.0),
        }
    }

    fn weighted_sum(&self, inputs: &[f32]) -> f32 {
        self.weights
            .iter()
            .zip(inputs.iter())
            .map(|(weight, input)| weight * input)
            .sum::<f32>()
            + self.bias
    }

    fn crossover(&self, other: &Self, rng: &mut ThreadRng) -> Self {
        let weights = self
            .weights
            .iter()
            .zip(other.weights.iter())
            .map(|(left, right)| blend_gene(*left, *right, rng))
            .collect();

        Self {
            weights,
            bias: blend_gene(self.bias, other.bias, rng),
        }
    }

    fn mutate(&mut self, mutation: &MutationConfig, rng: &mut ThreadRng) {
        for weight in &mut self.weights {
            mutate_gene(weight, mutation, rng);
        }
        mutate_gene(&mut self.bias, mutation, rng);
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

fn blend_gene(left: f32, right: f32, rng: &mut ThreadRng) -> f32 {
    let alpha = rng.random_range(-0.25..1.25);
    (left * alpha + right * (1.0 - alpha)).clamp(GENE_MIN, GENE_MAX)
}

fn mutate_gene(gene: &mut f32, mutation: &MutationConfig, rng: &mut ThreadRng) {
    if rng.random_range(0.0..1.0) < mutation.reset_rate {
        *gene = rng.random_range(-1.5..1.5);
        return;
    }

    if rng.random_range(0.0..1.0) < mutation.rate {
        let delta = rng.random_range(-mutation.strength..mutation.strength)
            + rng.random_range(-mutation.strength..mutation.strength);
        *gene = (*gene + delta).clamp(GENE_MIN, GENE_MAX);
    }
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

#[derive(Serialize, Deserialize)]
struct SavedBest {
    fitness: u64,
    network: NeuralNetwork,
}

fn load_saved_best() -> Option<SavedBest> {
    let content = fs::read_to_string(BEST_BRAIN_PATH).ok()?;
    serde_json::from_str(&content).ok()
}

fn save_best_network(fitness: u64, network: &NeuralNetwork) {
    let saved = SavedBest {
        fitness,
        network: network.clone(),
    };

    if let Ok(json) = serde_json::to_string_pretty(&saved) {
        let _ = fs::write(BEST_BRAIN_PATH, json);
    }
}
