use bevy::{prelude::*, window::PrimaryWindow};
use rand::{Rng, rngs::ThreadRng};

fn main() {
    App::new()
        .add_plugins(
            DefaultPlugins
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "Flappy Bird".to_string(),
                        resolution: (512.0, 512.0).into(),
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
        .add_systems(OnEnter(GameState::Loading), start_game)
        .add_systems(OnEnter(GameState::PreTraining), start_train)
        .add_systems(
            Update,
            (update_bird, check_death, apply_skill).run_if(in_state(GameState::Running)),
        )
        .add_systems(
            Update,
            (check_death_train, update_train_bird).run_if(in_state(GameState::Training)),
        )
        .add_systems(
            Update,
            update_pipes.run_if(in_state(GameState::Running).or(in_state(GameState::Training))),
        )
        .add_systems(
            FixedUpdate,
            update_score.run_if(in_state(GameState::Running).or(in_state(GameState::Training))),
        )
        .add_systems(OnExit(GameState::Running), clear)
        .init_state::<GameState>()
        .insert_resource(Time::<Fixed>::from_seconds(0.5))
        .run();
}

const PIXEL_RATIO: f32 = 4.0;

const GRAVITY: f32 = 1400.;
const FLAP_FORCE: f32 = 350.;
const RATIO_ANGLE: f32 = 9.;

const PIPE_AMOUNT: usize = 4;
const PIPE_WIDTH: f32 = 18.;
const PIPE_HEIGHT: f32 = 144.;
const PIPE_VERTICAL_GAP: f32 = 15.;
const PIPE_VERTICAL_OFFSET: f32 = 30.;
const PIPE_HORIZONTAL_GAP: f32 = 60.;
const PIPE_SPEED: f32 = 200.;

#[derive(Resource)]
pub struct GameAssets {
    pub bird: Handle<Image>,
    pub pipe: Handle<Image>,
    pub size: f32,
}

#[derive(States, Default, Clone, Eq, PartialEq, Debug, Hash)]
pub enum GameState {
    #[default]
    Menu,
    Loading,
    PreTraining,
    Running,
    Training,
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
struct Ability {
    resistance: bool,
    slowdown: bool,
    timer: Timer,
}

#[derive(Component)]
struct NetWork {
    weights: [f32; 3],
}

fn set_up_menu(mut commands: Commands) {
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
            Text::new("Press Space to Start"),
            TextFont {
                font_size: 16.0,
                ..default()
            },
            Node {
                height: Val::Px(100.),
                ..default()
            },
        ));
}

fn menu(
    mut commands: Commands,
    key: Res<ButtonInput<KeyCode>>,
    mut next_state: ResMut<NextState<GameState>>,
    query: Query<Entity, With<Menu>>,
) {
    if key.just_pressed(KeyCode::Space) {
        commands.entity(query.single().unwrap()).despawn();
        next_state.set(GameState::Loading);
    }
    if key.just_pressed(KeyCode::Tab) {
        commands.entity(query.single().unwrap()).despawn();
        next_state.set(GameState::PreTraining);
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
    commands.spawn(Camera2d::default());
    commands.spawn((
        Score(0),
        Text::new("Your Score: 0"),
        TextColor(Color::srgb(0.1, 0.1, 0.1)),
    ));
}

fn start_game(
    mut commands: Commands,
    game_assets: Res<GameAssets>,
    mut state: ResMut<NextState<GameState>>,
    mut query: Query<&mut Score>,
) {
    commands.spawn((
        Sprite {
            image: game_assets.bird.clone(),
            ..Default::default()
        },
        Transform::IDENTITY.with_scale(Vec3::splat(PIXEL_RATIO)),
        Bird { velocity: 0.0 },
        Ability {
            resistance: false,
            slowdown: false,
            timer: Timer::from_seconds(2.0, TimerMode::Repeating),
        },
    ));

    let mut rand = rand::rng();
    spawn_pipes(
        &mut commands,
        &mut rand,
        game_assets.size,
        &game_assets.pipe,
    );
    query.single_mut().unwrap().0 = 0;
    state.set(GameState::Running);
}

fn start_train(
    mut commands: Commands,
    game_assets: Res<GameAssets>,
    mut state: ResMut<NextState<GameState>>,
    mut query: Query<&mut Score>,
) {
    let mut rng = rand::rng();
    for i in 0..10 {
        let weight = [
            rng.random_range(-1.0..1.0),
            rng.random_range(-1.0..1.0),
            rng.random_range(-1.0..1.0),
        ];
        commands.spawn((
            Sprite {
                image: game_assets.bird.clone(),
                ..Default::default()
            },
            Transform::from_xyz(0.0, i as f32 * 32. - 128., 0.0)
                .with_scale(Vec3::splat(PIXEL_RATIO)),
            Bird { velocity: 0.0 },
            NetWork {
                weights: weight.into(),
            },
        ));
    }

    let mut rand = rand::rng();
    spawn_pipes(
        &mut commands,
        &mut rand,
        game_assets.size,
        &game_assets.pipe,
    );
    query.single_mut().unwrap().0 = 0;
    state.set(GameState::Training);
}

fn update_score(mut query: Query<(&mut Score, &mut Text)>) {
    let (mut score, mut text) = query.single_mut().unwrap();
    **text = format!("Your Score: {}", score.0);
    score.0 += 100;
}

fn update_bird(
    mut query: Query<(&mut Transform, &mut Bird, &mut Ability)>,
    time: Res<Time<Real>>,
    key: Res<ButtonInput<KeyCode>>,
) {
    if let Ok((mut transform, mut bird, mut ability)) = query.single_mut() {
        if ability.slowdown {
            bird.velocity *= 0.95;
        }
        if key.just_pressed(KeyCode::Space) {
            bird.velocity = FLAP_FORCE;
        }

        if ability.slowdown {
            ability.timer.tick(time.delta());
            if ability.timer.just_finished() {
                ability.slowdown = false;
            }
        }

        if key.just_pressed(KeyCode::KeyC) {
            ability.slowdown = !ability.slowdown;
        }

        bird.velocity -= GRAVITY * time.delta_secs();
        transform.translation.y += bird.velocity * time.delta_secs();

        transform.rotation = Quat::from_rotation_z(
            f32::clamp(bird.velocity / RATIO_ANGLE, -90.0, 90.0).to_radians(),
        );
    }
}

fn update_train_bird(
    mut query: Query<(&mut Transform, &mut Bird, &NetWork)>,
    pipes: Query<(&Transform, &Pipe), Without<Bird>>,
    time: Res<Time>,
) {
    for (mut transform, mut bird, network) in query.iter_mut() {
        // Update the transform and network as needed
        let mut min_distance = f32::INFINITY;
        let mut y_distance = 0.0;
        for (pipe_transform, pipe) in pipes.iter() {
            if pipe.0 < 0. {
                continue;
            }
            let distance = pipe_transform.translation.x - transform.translation.x;
            if distance > 0. && distance < min_distance {
                min_distance = distance;
                y_distance = pipe_transform.translation.y - transform.translation.y;
            }
        }

        let w_1 = bird.velocity;
        let w_2 = y_distance;
        let w_3 = min_distance;

        let input = [w_1, w_2, w_3];

        let mut output = 0.;
        for i in 0..3 {
            output += input[i] * network.weights[i];
        }

        if output > 0. {
            bird.velocity = FLAP_FORCE;
        }

        bird.velocity -= GRAVITY * time.delta_secs();
        transform.translation.y += bird.velocity * time.delta_secs();

        transform.rotation = Quat::from_rotation_z(
            f32::clamp(bird.velocity / RATIO_ANGLE, -90.0, 90.0).to_radians(),
        );
    }
}

fn update_pipes(mut query: Query<(&Pipe, &mut Transform)>, time: Res<Time>, game: Res<GameAssets>) {
    let mut rand = rand::rng();
    let y_off = generate_offset(&mut rand);
    for (pipe, mut transform) in query.iter_mut() {
        transform.translation.x -= PIPE_SPEED * time.delta_secs();

        if PIPE_WIDTH * PIXEL_RATIO / 2. + transform.translation.x < -game.size / 2. {
            transform.translation.x += PIPE_AMOUNT as f32 * PIPE_HORIZONTAL_GAP * PIXEL_RATIO;
            transform.translation.y = get_centered_pipe_position() * pipe.0 + y_off;
        }
    }
}

fn check_death(
    bird: Query<(&Transform, &Ability), With<Bird>>,
    pipes: Query<&Transform, With<Pipe>>,
    mut state: ResMut<NextState<GameState>>,
) {
    if let Ok((bird_transform, ability)) = bird.single() {
        if ability.resistance {
            return;
        }
        if bird_transform.translation.y < -256. || bird_transform.translation.y > 256. {
            state.set(GameState::Menu);
            return;
        }
        for pipe_transform in pipes.iter() {
            let pipe_rect = Rect::from_center_size(
                pipe_transform.translation.truncate(),
                Vec2::new(PIPE_WIDTH * PIXEL_RATIO, PIPE_HEIGHT * PIXEL_RATIO),
            );
            let bird_rect = Rect::from_center_size(
                bird_transform.translation.truncate(),
                Vec2::new(12.0 * PIXEL_RATIO, 8.0 * PIXEL_RATIO),
            );
            if collision(&pipe_rect, &bird_rect) {
                state.set(GameState::Menu);
                break;
            }
        }
    }
}

fn check_death_train(
    bird: Query<(&Transform, Entity), With<Bird>>,
    pipes: Query<&Transform, With<Pipe>>,
    mut commands: Commands,
) {
    for (bird_transform, entity) in bird.iter() {
        if bird_transform.translation.y < -256. || bird_transform.translation.y > 256. {
            commands.entity(entity).despawn();
            break;
        }
        for pipe_transform in pipes.iter() {
            let pipe_rect = Rect::from_center_size(
                pipe_transform.translation.truncate(),
                Vec2::new(PIPE_WIDTH * PIXEL_RATIO, PIPE_HEIGHT * PIXEL_RATIO),
            );
            let bird_rect = Rect::from_center_size(
                bird_transform.translation.truncate(),
                Vec2::new(12.0 * PIXEL_RATIO, 8.0 * PIXEL_RATIO),
            );
            if collision(&pipe_rect, &bird_rect) {
                commands.entity(entity).despawn();
                break;
            }
        }
    }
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

fn apply_skill(mut time: ResMut<Time<Virtual>>, ability: Query<&Ability>) {
    if let Ok(ability) = ability.single() {
        if ability.slowdown {
            time.set_relative_speed(0.5);
        } else {
            time.set_relative_speed(1.0);
        }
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

fn clear(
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
