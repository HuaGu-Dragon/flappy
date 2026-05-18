mod genetic;

use bevy::{
    prelude::*,
    window::{PrimaryWindow, WindowResolution},
};
use genetic::{NeuralNetwork, SENSOR_COUNT, TrainingSession};
use rand::{RngExt, rngs::ThreadRng};

fn main() {
    App::new()
        .add_plugins(
            DefaultPlugins
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "Flappy Bird".to_string(),
                        resolution: WindowResolution::new(512, 512),
                        position: WindowPosition::Centered(MonitorSelection::Primary),
                        ..Default::default()
                    }),
                    ..Default::default()
                })
                .set(ImagePlugin::default_nearest()),
        )
        .add_systems(Startup, set_up)
        .add_systems(OnEnter(GameState::Menu), set_up_menu)
        .add_systems(Update, menu.run_if(in_state(GameState::Menu)))
        .add_systems(OnEnter(GameState::Loading), start_round)
        .add_systems(Update, exit_to_menu.run_if(in_state(GameState::Playing)))
        .add_systems(
            Update,
            update_player_birds
                .run_if(in_state(GameState::Playing).and(in_game_mode))
                .before(update_pipes),
        )
        .add_systems(
            Update,
            update_network_birds
                .run_if(in_state(GameState::Playing))
                .before(update_pipes),
        )
        .add_systems(
            Update,
            update_pipes
                .run_if(in_state(GameState::Playing))
                .before(check_bird_deaths),
        )
        .add_systems(
            Update,
            check_bird_deaths.run_if(in_state(GameState::Playing)),
        )
        .add_systems(Update, update_score.run_if(in_state(GameState::Playing)))
        .add_systems(OnExit(GameState::Playing), clear_round)
        .init_state::<GameState>()
        .insert_resource(GameMode::default())
        .insert_resource(TrainingSession::default())
        .run();
}

const PIXEL_RATIO: f32 = 4.0;

const GRAVITY: f32 = 1000.;
const FLAP_FORCE: f32 = 340.;
const RATIO_ANGLE: f32 = 9.;

const GAME_BIRD_COUNT: usize = 1;
const TRAINING_BIRD_COUNT: usize = 50;
const TRAINING_TIME_SCALE: f32 = 4.0;
const TRAINING_FLAP_THRESHOLD: f32 = 0.5;

const PIPE_AMOUNT: usize = 4;
const PIPE_WIDTH: f32 = 18.;
const PIPE_HEIGHT: f32 = 144.;
const PIPE_VERTICAL_GAP: f32 = 18.;
const PIPE_VERTICAL_OFFSET: f32 = 22.;
const PIPE_HORIZONTAL_GAP: f32 = 75.;
const PIPE_BASE_SPEED: f32 = 160.;
const PIPE_SPEED_ACCELERATION: f32 = 6.;
const PIPE_MAX_SPEED: f32 = 260.;
const BIRD_WIDTH: f32 = 12.0;
const BIRD_HEIGHT: f32 = 8.0;

#[derive(Resource)]
pub struct GameAssets {
    pub bird: Handle<Image>,
    pub pipe: Handle<Image>,
    pub size: f32,
}

#[derive(Resource, Default, Clone, Copy, Eq, PartialEq, Debug)]
enum GameMode {
    #[default]
    Game,
    Training,
}

#[derive(States, Default, Clone, Eq, PartialEq, Debug, Hash)]
pub enum GameState {
    #[default]
    Menu,
    Loading,
    Playing,
}

#[derive(Component)]
struct Bird {
    velocity: f32,
}

#[derive(Component)]
struct Score(u64);

#[derive(Component)]
struct Pipe(f32);

#[derive(Component)]
struct Menu;

#[derive(Component)]
struct Network {
    population_index: Option<usize>,
    brain: NeuralNetwork,
}

#[derive(Component)]
struct PlayerBird;

#[derive(Component)]
struct BestBird;

fn in_game_mode(mode: Res<GameMode>) -> bool {
    *mode == GameMode::Game
}

fn set_up_menu(mut commands: Commands, mut time: ResMut<Time<Virtual>>) {
    time.set_relative_speed(1.0);

    commands
        .spawn((
            Node {
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            Menu,
        ))
        .with_child((
            Text::new("Press Space to Start\nPress T to Train"),
            TextFont {
                font_size: 16.0,
                ..default()
            },
            TextLayout::new_with_justify(Justify::Center),
            Node {
                height: Val::Px(100.),
                ..default()
            },
        ));
}

fn menu(
    mut commands: Commands,
    key: Res<ButtonInput<KeyCode>>,
    mut mode: ResMut<GameMode>,
    mut next_state: ResMut<NextState<GameState>>,
    mut training: ResMut<TrainingSession>,
    query: Query<Entity, With<Menu>>,
) {
    let selected_mode = if key.just_pressed(KeyCode::Space) {
        Some(GameMode::Game)
    } else if key.just_pressed(KeyCode::KeyT) {
        Some(GameMode::Training)
    } else {
        None
    };

    if let Some(selected_mode) = selected_mode {
        if let Ok(menu_entity) = query.single() {
            commands.entity(menu_entity).despawn();
        }
        if selected_mode == GameMode::Training {
            training.reset();
        }
        *mode = selected_mode;
        next_state.set(GameState::Loading);
    }
}

fn set_up(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    window: Query<&Window, With<PrimaryWindow>>,
) {
    let window = window.single().unwrap();
    commands.insert_resource(GameAssets {
        bird: asset_server.load("bird.png"),
        pipe: asset_server.load("pipe.png"),
        size: window.width(),
    });
    commands.insert_resource(ClearColor(Color::srgb(0.5, 0.7, 0.8)));
    commands.spawn(Camera2d);
    commands.spawn((
        Score(0),
        Text::new("Your Score: 0"),
        TextColor(Color::srgb(0.1, 0.1, 0.1)),
    ));
}

fn start_round(
    mut commands: Commands,
    game_assets: Res<GameAssets>,
    mode: Res<GameMode>,
    mut training: ResMut<TrainingSession>,
    mut state: ResMut<NextState<GameState>>,
    mut time: ResMut<Time<Virtual>>,
    mut query: Query<(&mut Score, &mut Text)>,
) {
    time.set_relative_speed(match *mode {
        GameMode::Game => 1.0,
        GameMode::Training => TRAINING_TIME_SCALE,
    });

    spawn_birds(&mut commands, &game_assets, *mode, &mut training);

    let mut rand = rand::rng();
    spawn_pipes(
        &mut commands,
        &mut rand,
        game_assets.size,
        &game_assets.pipe,
    );
    let (mut score, mut text) = query.single_mut().unwrap();
    score.0 = 0;
    **text = format_score_text(
        score.0,
        *mode,
        training.generation(),
        training.current_best_fitness(),
        training.last_generation_best_fitness(),
        training.best_ever_fitness(),
    );
    state.set(GameState::Playing);
}

fn spawn_birds(
    commands: &mut Commands,
    game_assets: &GameAssets,
    mode: GameMode,
    training: &mut TrainingSession,
) {
    match mode {
        GameMode::Game => {
            spawn_player_birds(commands, game_assets, training);
        }
        GameMode::Training => {
            spawn_training_birds(commands, game_assets, training);
        }
    }
}

fn spawn_player_birds(
    commands: &mut Commands,
    game_assets: &GameAssets,
    training: &TrainingSession,
) {
    for _ in 0..GAME_BIRD_COUNT {
        commands.spawn((
            Sprite {
                image: game_assets.bird.clone(),
                ..Default::default()
            },
            Transform::IDENTITY.with_scale(Vec3::splat(PIXEL_RATIO)),
            Bird { velocity: 0.0 },
            PlayerBird,
        ));
    }

    if let Some(brain) = training.best_network() {
        commands.spawn((
            Sprite {
                image: game_assets.bird.clone(),
                color: Color::srgba(0.1, 0.9, 0.3, 0.55),
                ..Default::default()
            },
            Transform::from_xyz(0.0, 0.0, 1.0).with_scale(Vec3::splat(PIXEL_RATIO)),
            Bird { velocity: 0.0 },
            Network {
                population_index: None,
                brain: brain.clone(),
            },
            BestBird,
        ));
    }
}

fn spawn_training_birds(
    commands: &mut Commands,
    game_assets: &GameAssets,
    training: &mut TrainingSession,
) {
    training.prepare_generation(TRAINING_BIRD_COUNT);

    for (i, brain) in training.population() {
        commands.spawn((
            Sprite {
                image: game_assets.bird.clone(),
                ..Default::default()
            },
            Transform::IDENTITY.with_scale(Vec3::splat(PIXEL_RATIO)),
            Bird { velocity: 0.0 },
            Network {
                population_index: Some(i),
                brain: brain.clone(),
            },
        ));
    }
}

fn update_score(
    mut query: Query<(&mut Score, &mut Text)>,
    mode: Res<GameMode>,
    training: Res<TrainingSession>,
    time: Res<Time>,
) {
    let (mut score, mut text) = query.single_mut().unwrap();
    score.0 += (time.delta_secs() * 1000.0) as u64;
    **text = format_score_text(
        score.0,
        *mode,
        training.generation(),
        training.current_best_fitness(),
        training.last_generation_best_fitness(),
        training.best_ever_fitness(),
    );
}

fn format_score_text(
    score: u64,
    mode: GameMode,
    generation: u64,
    current_best_fitness: u64,
    last_generation_best_fitness: u64,
    best_ever_fitness: u64,
) -> String {
    match mode {
        GameMode::Game => format!("Your Score: {}", score),
        GameMode::Training => {
            format!(
                "Generation: {}\nScore: {}\nCurrent Best: {}\nLast Best: {}\nBest Ever: {}",
                generation,
                score,
                current_best_fitness,
                last_generation_best_fitness,
                best_ever_fitness
            )
        }
    }
}

fn update_player_birds(
    mut query: Query<(&mut Transform, &mut Bird), Without<Network>>,
    time: Res<Time>,
    key: Res<ButtonInput<KeyCode>>,
) {
    for (mut transform, mut bird) in query.iter_mut() {
        if key.just_pressed(KeyCode::Space) {
            bird.velocity = FLAP_FORCE;
        }

        apply_bird_physics(&mut transform, &mut bird, time.delta_secs());
    }
}

fn update_network_birds(
    mut query: Query<(&mut Transform, &mut Bird, &Network)>,
    pipes: Query<(&Transform, &Pipe), Without<Bird>>,
    time: Res<Time>,
) {
    for (mut transform, mut bird, network) in query.iter_mut() {
        let mut pipe_distance_to_trailing_edge = f32::INFINITY;
        let mut gap_center_y = 0.0;
        for (pipe_transform, pipe) in pipes.iter() {
            if pipe.0 < 0. {
                continue;
            }
            let trailing_edge_x =
                pipe_transform.translation.x + (PIPE_WIDTH + BIRD_WIDTH) * PIXEL_RATIO / 2.0;
            let distance = trailing_edge_x - transform.translation.x;
            if distance >= 0.0 && distance < pipe_distance_to_trailing_edge {
                pipe_distance_to_trailing_edge = distance;
                // Pipe(1.0) is the upper pipe; subtracting this offset gives the gap center.
                gap_center_y = pipe_transform.translation.y - get_centered_pipe_position();
            }
        }

        let pipe_distance = pipe_distance_to_trailing_edge.min(512.0);
        let input = build_training_inputs(
            transform.translation.y,
            bird.velocity,
            pipe_distance,
            gap_center_y,
        );
        let output = network.brain.activate(input);

        if output > TRAINING_FLAP_THRESHOLD {
            bird.velocity = FLAP_FORCE;
        }

        apply_bird_physics(&mut transform, &mut bird, time.delta_secs());
    }
}

fn build_training_inputs(
    bird_y: f32,
    bird_velocity: f32,
    pipe_distance: f32,
    gap_center_y: f32,
) -> [f32; SENSOR_COUNT] {
    [
        (bird_y / 256.0).clamp(-1.0, 1.0),
        (bird_velocity / 600.0).clamp(-1.0, 1.0),
        (pipe_distance / 512.0).clamp(0.0, 1.0),
        (gap_center_y / 256.0).clamp(-1.0, 1.0),
    ]
}

fn exit_to_menu(
    key: Res<ButtonInput<KeyCode>>,
    mut mode: ResMut<GameMode>,
    mut state: ResMut<NextState<GameState>>,
    mut time: ResMut<Time<Virtual>>,
) {
    if key.just_pressed(KeyCode::Escape) {
        time.set_relative_speed(1.0);
        *mode = GameMode::Game;
        state.set(GameState::Menu);
    }
}

fn apply_bird_physics(transform: &mut Transform, bird: &mut Bird, delta_secs: f32) {
    bird.velocity -= GRAVITY * delta_secs;
    transform.translation.y += bird.velocity * delta_secs;

    transform.rotation =
        Quat::from_rotation_z(f32::clamp(bird.velocity / RATIO_ANGLE, -90.0, 90.0).to_radians());
}

fn update_pipes(
    mut query: Query<(&Pipe, &mut Transform)>,
    time: Res<Time>,
    game: Res<GameAssets>,
    score: Query<&Score>,
) {
    let mut rand = rand::rng();
    let y_off = generate_offset(&mut rand);
    let score = score.single().map(|score| score.0).unwrap_or_default();
    let pipe_speed = current_pipe_speed(score);

    for (pipe, mut transform) in query.iter_mut() {
        transform.translation.x -= pipe_speed * time.delta_secs();

        if PIPE_WIDTH * PIXEL_RATIO / 2. + transform.translation.x < -game.size / 2. {
            transform.translation.x += PIPE_AMOUNT as f32 * PIPE_HORIZONTAL_GAP * PIXEL_RATIO;
            transform.translation.y = get_centered_pipe_position() * pipe.0 + y_off;
        }
    }
}

fn current_pipe_speed(score: u64) -> f32 {
    let elapsed_seconds = score as f32 / 1000.0;
    (PIPE_BASE_SPEED + elapsed_seconds * PIPE_SPEED_ACCELERATION).min(PIPE_MAX_SPEED)
}

type BirdQuery<'world, 'state, 'a> = Query<
    'world,
    'state,
    (
        &'a Transform,
        Entity,
        Option<&'a Network>,
        Option<&'a PlayerBird>,
    ),
    With<Bird>,
>;

fn check_bird_deaths(
    bird: BirdQuery,
    pipes: Query<&Transform, With<Pipe>>,
    mode: Res<GameMode>,
    score: Query<&Score>,
    mut training: ResMut<TrainingSession>,
    mut commands: Commands,
    mut state: ResMut<NextState<GameState>>,
) {
    let mut birds_to_despawn = Vec::new();
    let current_fitness = score.single().map(|score| score.0).unwrap_or_default();

    let mut player_dead = false;

    for (bird_transform, entity, network, player) in bird.iter() {
        if is_bird_dead(bird_transform, &pipes) {
            if let Some(index) = network.and_then(|network| network.population_index) {
                training.record_fitness(index, current_fitness);
            }
            if player.is_some() {
                player_dead = true;
            }
            birds_to_despawn.push(entity);
        }
    }

    let bird_count = bird.iter().len();
    let dead_count = birds_to_despawn.len();

    match *mode {
        GameMode::Game => {
            if player_dead || bird_count == 0 {
                state.set(GameState::Menu);
                return;
            }
        }
        GameMode::Training => {
            if bird_count == 0 || dead_count == bird_count {
                training.evolve_next_generation(TRAINING_BIRD_COUNT);
                state.set(GameState::Loading);
                return;
            }
        }
    }

    for entity in birds_to_despawn {
        commands.entity(entity).despawn();
    }
}

fn is_bird_dead(bird_transform: &Transform, pipes: &Query<&Transform, With<Pipe>>) -> bool {
    if bird_transform.translation.y < -256. || bird_transform.translation.y > 256. {
        return true;
    }

    let bird_rect = Rect::from_center_size(
        bird_transform.translation.truncate(),
        Vec2::new(BIRD_WIDTH * PIXEL_RATIO, BIRD_HEIGHT * PIXEL_RATIO),
    );

    for pipe_transform in pipes.iter() {
        let pipe_rect = Rect::from_center_size(
            pipe_transform.translation.truncate(),
            Vec2::new(PIPE_WIDTH * PIXEL_RATIO, PIPE_HEIGHT * PIXEL_RATIO),
        );
        if collision(&pipe_rect, &bird_rect) {
            return true;
        }
    }

    false
}

fn collision(rect: &Rect, other: &Rect) -> bool {
    rect.min.x < other.max.x
        && rect.max.x > other.min.x
        && rect.min.y < other.max.y
        && rect.max.y > other.min.y
}

fn get_centered_pipe_position() -> f32 {
    (PIPE_HEIGHT / 2. + PIPE_VERTICAL_GAP) * PIXEL_RATIO
}

fn spawn_pipes(
    command: &mut Commands,
    rand: &mut ThreadRng,
    window_width: f32,
    pipe_image: &Handle<Image>,
) {
    for i in 0..PIPE_AMOUNT {
        let y_off = generate_offset(rand);
        let x_pos = window_width / 2. + PIPE_HORIZONTAL_GAP * PIXEL_RATIO * i as f32;
        spawn_pipe(
            command,
            pipe_image,
            Vec3::X * x_pos + Vec3::Y * (-get_centered_pipe_position() + y_off),
            -1.,
        );
        spawn_pipe(
            command,
            pipe_image,
            Vec3::X * x_pos + Vec3::Y * (get_centered_pipe_position() + y_off),
            1.,
        );
    }
}

fn spawn_pipe(command: &mut Commands, pipe_image: &Handle<Image>, translation: Vec3, is_down: f32) {
    command.spawn((
        Sprite {
            image: pipe_image.clone(),
            ..Default::default()
        },
        Transform::from_translation(translation).with_scale(Vec3::new(
            PIXEL_RATIO,
            PIXEL_RATIO * -is_down,
            PIXEL_RATIO,
        )),
        Pipe(is_down),
    ));
}

fn generate_offset(rand: &mut ThreadRng) -> f32 {
    rand.random_range(-PIPE_VERTICAL_OFFSET..PIPE_VERTICAL_OFFSET) * PIXEL_RATIO
}

fn clear_round(
    mut commands: Commands,
    bird: Query<Entity, With<Bird>>,
    pipes: Query<Entity, With<Pipe>>,
) {
    for entity in bird.iter() {
        commands.entity(entity).despawn();
    }
    for entity in pipes.iter() {
        commands.entity(entity).despawn();
    }
}
