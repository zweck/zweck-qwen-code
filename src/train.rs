mod boost {
    // Holding boost should spend one unit of charge and add 3 to speed per tick, capped at 60. No charge or no Held means no change. Avoid overflow even when speed is 255.
    use bevy_ecs::prelude::*;
    #[derive(Component)]
    struct Charge(u8);
    #[derive(Component)]
    struct Speed(u8);
    #[derive(Component)]
    struct Held;

    // Answer
    fn tick(mut cars: Query<(&mut Charge, &mut Speed), With<Held>>) {
        for (mut charge, mut speed) in &mut cars {
            if charge.0 > 0 {
                charge.0 -= 1;
                speed.0 = speed.0.saturating_add(3).min(60);
            }
        }
    }

    #[test]
    fn check() {
        let mut w = World::new();
        let a = w.spawn((Charge(1), Speed(23), Held)).id();
        let b = w.spawn((Charge(2), Speed(255), Held)).id();
        let c = w.spawn((Charge(2), Speed(12))).id();
        let mut s = Schedule::default();
        s.add_systems(tick);
        s.run(&mut w);
        s.run(&mut w);
        assert_eq!(w.get::<Speed>(a).unwrap().0, 26);
        assert_eq!(w.get::<Charge>(a).unwrap().0, 0);
        assert_eq!(w.get::<Speed>(b).unwrap().0, 60);
        assert_eq!(w.get::<Charge>(c).unwrap().0, 2);
    }
}

mod checkpoint {
    // Process a pending gate crossing once, removing Crossed even for wrong gates. Advance only if the index matches next. Gates are 0, 1 and 2 in that order. Wrapping from 2 completes a lap. Saturate the lap counter.
    use bevy_ecs::prelude::*;
    #[derive(Component)]
    struct Race {
        next: u8,
        laps: u16,
    }
    #[derive(Component)]
    struct Crossed(u8);

    // Answer
    fn tick(mut commands: Commands, mut cars: Query<(Entity, &mut Race, &Crossed)>) {
        for (car, mut race, gate) in &mut cars {
            commands.entity(car).remove::<Crossed>();
            if gate.0 != race.next {
                continue;
            }
            race.next = (race.next + 1) % 3;
            if race.next == 0 {
                race.laps = race.laps.saturating_add(1);
            }
        }
    }

    #[test]
    fn check() {
        let mut w = World::new();
        let a = w.spawn((Race { next: 2, laps: 1 }, Crossed(2))).id();
        let b = w.spawn((Race { next: 1, laps: 0 }, Crossed(2))).id();
        let mut s = Schedule::default();
        s.add_systems(tick);
        s.run(&mut w);
        let race = w.get::<Race>(a).unwrap();
        assert_eq!((race.next, race.laps), (0, 2));
        assert!(w.get::<Crossed>(b).is_none());
        assert_eq!(w.get::<Race>(b).unwrap().next, 1);
        w.entity_mut(a).insert(Crossed(0));
        s.run(&mut w);
        assert_eq!(w.get::<Race>(a).unwrap().next, 1);
    }
}

mod personal_best {
    // A new lap time arrives as a component. Keep the fastest positive lap in the Best resource across all cars and previous ticks. Drain the times without despawning the racers.
    use bevy_ecs::prelude::*;
    #[derive(Component)]
    struct LapMs(u32);
    #[derive(Resource)]
    struct Best(Option<u32>);

    // Answer
    fn tick(mut commands: Commands, mut best: ResMut<Best>, laps: Query<(Entity, &LapMs)>) {
        for (car, lap) in &laps {
            if lap.0 > 0 {
                best.0 = Some(best.0.map_or(lap.0, |old| old.min(lap.0)));
            }
            commands.entity(car).remove::<LapMs>();
        }
    }

    #[test]
    fn check() {
        let mut w = World::new();
        w.insert_resource(Best(None));
        let a = w.spawn(LapMs(78)).id();
        w.spawn(LapMs(0));
        w.spawn(LapMs(64));
        let mut s = Schedule::default();
        s.add_systems(tick);
        s.run(&mut w);
        assert_eq!(w.resource::<Best>().0, Some(64));
        assert!(!w.entity(a).contains::<LapMs>());
        w.entity_mut(a).insert(LapMs(80));
        s.run(&mut w);
        assert_eq!(w.resource::<Best>().0, Some(64));
    }
}

mod grip {
    // Repair the assumption that every car has tyres fitted. Recompute Grip from the optional Tyres value, defaulting to 80. In rain multiply by 3/4 rounded down. The full u8 range is valid.
    use bevy_ecs::prelude::*;
    #[derive(Resource)]
    struct Raining(bool);
    #[derive(Component)]
    struct Tyres(u8);
    #[derive(Component)]
    struct Grip(u8);

    // Answer
    fn tick(rain: Res<Raining>, mut cars: Query<(&mut Grip, Option<&Tyres>)>) {
        for (mut grip, tyres) in &mut cars {
            let base = tyres.map_or(80, |t| t.0);
            grip.0 = if rain.0 {
                (u16::from(base) * 3 / 4) as u8
            } else {
                base
            };
        }
    }

    #[test]
    fn check() {
        let mut w = World::new();
        w.insert_resource(Raining(true));
        let a = w.spawn(Grip(1)).id();
        let b = w.spawn((Grip(0), Tyres(255))).id();
        let mut s = Schedule::default();
        s.add_systems(tick);
        s.run(&mut w);
        assert_eq!(w.get::<Grip>(a).unwrap().0, 60);
        assert_eq!(w.get::<Grip>(b).unwrap().0, 191);
        w.resource_mut::<Raining>().0 = false;
        s.run(&mut w);
        assert_eq!(w.get::<Grip>(b).unwrap().0, 255);
    }
}

mod ghost {
    // A replay scrubs to a global frame. Set each ghost's X to the matching sample, holding its final sample past the end. Empty recordings must leave X alone.
    use bevy_ecs::prelude::*;
    #[derive(Resource)]
    struct Frame(usize);
    #[derive(Component)]
    struct Recording(Vec<i32>);
    #[derive(Component)]
    struct X(i32);

    // Answer
    fn tick(frame: Res<Frame>, mut ghosts: Query<(&Recording, &mut X)>) {
        for (recording, mut x) in &mut ghosts {
            if let Some(&sample) = recording.0.get(frame.0).or_else(|| recording.0.last()) {
                x.0 = sample;
            }
        }
    }

    #[test]
    fn check() {
        let mut w = World::new();
        w.insert_resource(Frame(1));
        let a = w.spawn((Recording(vec![4, 9, 2]), X(0))).id();
        let b = w.spawn((Recording(vec![]), X(-1))).id();
        let mut s = Schedule::default();
        s.add_systems(tick);
        s.run(&mut w);
        assert_eq!(w.get::<X>(a).unwrap().0, 9);
        w.resource_mut::<Frame>().0 = usize::MAX;
        s.run(&mut w);
        assert_eq!(w.get::<X>(a).unwrap().0, 2);
        assert_eq!(w.get::<X>(b).unwrap().0, -1);
    }
}

mod steering {
    // Move steering toward the requested angle by at most 5 degrees per tick. Fix overshoot for small errors and avoid i16 overflow when reversing lock.
    use bevy_ecs::prelude::*;
    #[derive(Component)]
    struct Steering {
        actual: i16,
        target: i16,
    }

    // Answer
    fn tick(mut wheels: Query<&mut Steering>) {
        for mut wheel in &mut wheels {
            let error = i32::from(wheel.target) - i32::from(wheel.actual);
            wheel.actual += error.clamp(-5, 5) as i16;
        }
    }

    #[test]
    fn check() {
        let mut w = World::new();
        let mut s = Schedule::default();
        s.add_systems(tick);
        for (actual, target, expected) in
            [(2, 4, 4), (5, -10, 0), (i16::MIN, i16::MAX, i16::MIN + 5)]
        {
            let car = w.spawn(Steering { actual, target }).id();
            s.run(&mut w);
            assert_eq!(w.get::<Steering>(car).unwrap().actual, expected);
        }
    }
}

mod brakes {
    // Update brake lights only on cars with a new or changed Pedal. The lamp should be on for 15 percent pressure or higher. An unchanged pedal must leave a manual light override intact.
    use bevy_ecs::prelude::*;
    #[derive(Component)]
    struct Pedal(u8);
    #[derive(Component)]
    struct Lamp(bool);

    // Answer
    fn tick(mut cars: Query<(&Pedal, &mut Lamp), Changed<Pedal>>) {
        for (pedal, mut lamp) in &mut cars {
            lamp.0 = pedal.0 >= 15;
        }
    }

    #[test]
    fn check() {
        let mut w = World::new();
        let a = w.spawn((Pedal(14), Lamp(true))).id();
        let mut s = Schedule::default();
        s.add_systems(tick);
        s.run(&mut w);
        assert!(!w.get::<Lamp>(a).unwrap().0);
        w.get_mut::<Lamp>(a).unwrap().0 = true;
        s.run(&mut w);
        assert!(w.get::<Lamp>(a).unwrap().0);
        w.get_mut::<Lamp>(a).unwrap().0 = false;
        w.get_mut::<Pedal>(a).unwrap().0 = 15;
        s.run(&mut w);
        assert!(w.get::<Lamp>(a).unwrap().0);
    }
}

mod pit {
    // On entering the pit, give a car 12 fuel once, capped at 100. Leaving and entering again should grant a new refill. The pit marker is owned by another system.
    use bevy_ecs::prelude::*;
    #[derive(Component)]
    struct InPit;
    #[derive(Component)]
    struct Fuel(u8);

    // Answer
    fn tick(mut visitors: Query<&mut Fuel, Added<InPit>>) {
        for mut fuel in &mut visitors {
            fuel.0 = fuel.0.saturating_add(12).min(100);
        }
    }

    #[test]
    fn check() {
        let mut w = World::new();
        let a = w.spawn((Fuel(84), InPit)).id();
        let mut s = Schedule::default();
        s.add_systems(tick);
        s.run(&mut w);
        s.run(&mut w);
        assert_eq!(w.get::<Fuel>(a).unwrap().0, 96);
        w.entity_mut(a).remove::<InPit>();
        s.run(&mut w);
        w.entity_mut(a).insert(InPit);
        s.run(&mut w);
        assert_eq!(w.get::<Fuel>(a).unwrap().0, 100);
    }
}

mod armor {
    // Apply each pending hit once and remove the hit marker. Optional armor reduces damage by its rating, never below zero. HP must not wrap on lethal hits.
    use bevy_ecs::prelude::*;
    #[derive(Component)]
    struct Hp(u16);
    #[derive(Component)]
    struct Armor(u16);
    #[derive(Component)]
    struct Hit(u16);

    // Answer
    fn tick(mut commands: Commands, mut targets: Query<(Entity, &mut Hp, &Hit, Option<&Armor>)>) {
        for (target, mut hp, hit, armor) in &mut targets {
            let damage = hit.0.saturating_sub(armor.map_or(0, |a| a.0));
            hp.0 = hp.0.saturating_sub(damage);
            commands.entity(target).remove::<Hit>();
        }
    }

    #[test]
    fn check() {
        let mut w = World::new();
        let a = w.spawn((Hp(9), Hit(3), Armor(8))).id();
        let b = w.spawn((Hp(5), Hit(20))).id();
        let c = w.spawn((Hp(7), Hit(5), Armor(2))).id();
        let mut s = Schedule::default();
        s.add_systems(tick);
        s.run(&mut w);
        s.run(&mut w);
        for (id, expected) in [(a, 9), (b, 0), (c, 4)] {
            assert_eq!(w.get::<Hp>(id).unwrap().0, expected);
            assert!(w.get::<Hit>(id).is_none());
        }
    }
}

mod poison {
    // Poison deals 2 damage on each remaining tick. Remove the effect as soon as it expires, including already expired effects. Keep the victim alive as an entity even at zero HP.
    use bevy_ecs::prelude::*;
    #[derive(Component)]
    struct Health(u8);
    #[derive(Component)]
    struct Poison {
        left: u8,
    }

    // Answer
    fn tick(mut commands: Commands, mut victims: Query<(Entity, &mut Health, &mut Poison)>) {
        for (entity, mut hp, mut poison) in &mut victims {
            if poison.left > 0 {
                hp.0 = hp.0.saturating_sub(2);
                poison.left -= 1;
            }
            if poison.left == 0 {
                commands.entity(entity).remove::<Poison>();
            }
        }
    }

    #[test]
    fn check() {
        let mut w = World::new();
        let a = w.spawn((Health(3), Poison { left: 2 })).id();
        let b = w.spawn((Health(4), Poison { left: 0 })).id();
        let mut s = Schedule::default();
        s.add_systems(tick);
        s.run(&mut w);
        assert_eq!(w.get::<Health>(a).unwrap().0, 1);
        assert_eq!(w.get::<Health>(b).unwrap().0, 4);
        assert!(w.get::<Poison>(b).is_none());
        s.run(&mut w);
        assert_eq!(w.get::<Health>(a).unwrap().0, 0);
        assert!(w.get::<Poison>(a).is_none());
    }
}

mod companion {
    // Fix a Bevy mutable query conflict. Companions copy the X of the player entity named by Follow, minus 2 with saturation. Entities marked Player must never move. Ignore missing or non-player targets.
    use bevy_ecs::prelude::*;
    #[derive(Component)]
    struct Player;
    #[derive(Component)]
    struct Follow(Entity);
    #[derive(Component)]
    struct X(i32);

    // Answer
    fn tick(
        players: Query<&X, With<Player>>,
        mut allies: Query<(&Follow, &mut X), Without<Player>>,
    ) {
        for (follow, mut x) in &mut allies {
            if let Ok(leader) = players.get(follow.0) {
                x.0 = leader.0.saturating_sub(2);
            }
        }
    }

    #[test]
    fn check() {
        let mut w = World::new();
        let a = w.spawn((X(10), Player)).id();
        let b = w.spawn((X(1), Follow(a))).id();
        let c = w.spawn((X(2), Follow(b))).id();
        let d = w.spawn((X(3), Follow(a), Player)).id();
        let mut s = Schedule::default();
        s.add_systems(tick);
        s.run(&mut w);
        assert_eq!(w.get::<X>(b).unwrap().0, 8);
        assert_eq!(w.get::<X>(c).unwrap().0, 2);
        assert_eq!(w.get::<X>(d).unwrap().0, 3);
        w.despawn(a);
        s.run(&mut w);
        assert_eq!(w.get::<X>(b).unwrap().0, 8);
    }
}

mod trade {
    // Process a single pending transfer of one coin, clearing the request even on failure. Reject a missing wallet, self-transfer, empty sender or full receiver without changing either balance.
    use bevy_ecs::prelude::*;
    #[derive(Component)]
    struct Coins(u8);
    #[derive(Resource)]
    struct Transfer(Option<(Entity, Entity)>);

    // Answer
    fn tick(mut request: ResMut<Transfer>, mut wallets: Query<&mut Coins>) {
        let Some((from, to)) = request.0.take() else {
            return;
        };
        let Ok([mut sender, mut receiver]) = wallets.get_many_mut([from, to]) else {
            return;
        };
        if sender.0 > 0 && receiver.0 < u8::MAX {
            sender.0 -= 1;
            receiver.0 += 1;
        }
    }

    #[test]
    fn check() {
        let mut w = World::new();
        let a = w.spawn(Coins(1)).id();
        let b = w.spawn(Coins(254)).id();
        let c = w.spawn(Coins(4)).id();
        let d = w.spawn_empty().id();
        let mut s = Schedule::default();
        s.add_systems(tick);
        for pair in [(a, b), (a, c), (c, b), (c, c), (d, c)] {
            w.insert_resource(Transfer(Some(pair)));
            s.run(&mut w);
            assert!(w.resource::<Transfer>().0.is_none());
        }
        for (e, n) in [(a, 0), (b, 255), (c, 4)] {
            assert_eq!(w.get::<Coins>(e).unwrap().0, n);
        }
    }
}

mod doors {
    // Unlock every door whose key ID is in the shared key ring. Remove only Locked. Keys are reusable, and unrelated locked objects must stay locked.
    use bevy_ecs::prelude::*;
    #[derive(Resource)]
    struct Keys(Vec<u16>);
    #[derive(Component)]
    struct Door;
    #[derive(Component)]
    struct Locked(u16);

    // Answer
    fn tick(mut commands: Commands, keys: Res<Keys>, doors: Query<(Entity, &Locked), With<Door>>) {
        for (entity, lock) in &doors {
            if keys.0.contains(&lock.0) {
                commands.entity(entity).remove::<Locked>();
            }
        }
    }

    #[test]
    fn check() {
        let mut w = World::new();
        w.insert_resource(Keys(vec![5]));
        let a = w.spawn((Door, Locked(5))).id();
        let b = w.spawn((Door, Locked(6))).id();
        let c = w.spawn(Locked(5)).id();
        let d = w.spawn((Door, Locked(5))).id();
        let mut s = Schedule::default();
        s.add_systems(tick);
        s.run(&mut w);
        for e in [a, d] {
            assert!(w.get::<Door>(e).is_some() && w.get::<Locked>(e).is_none());
        }
        for e in [b, c] {
            assert!(w.get::<Locked>(e).is_some());
        }
        assert_eq!(w.resource::<Keys>().0, vec![5]);
    }
}

mod experience {
    // Level up repeatedly for every 100 XP, retaining the remainder. Level 50 is the cap. Once there, discard all XP. Input levels are in 1..=50. Avoid a loop proportional to XP.
    use bevy_ecs::prelude::*;
    #[derive(Component)]
    struct Hero {
        level: u8,
        xp: u32,
    }

    // Answer
    fn tick(mut heroes: Query<&mut Hero>) {
        for mut hero in &mut heroes {
            let room = u32::from(50 - hero.level);
            hero.level += (hero.xp / 100).min(room) as u8;
            hero.xp = if hero.level == 50 { 0 } else { hero.xp % 100 };
        }
    }

    #[test]
    fn check() {
        let mut w = World::new();
        let mut s = Schedule::default();
        s.add_systems(tick);
        for (level, xp, expected) in [
            (1, 250, (3, 50)),
            (4, 99, (4, 99)),
            (50, 1, (50, 0)),
            (48, u32::MAX, (50, 0)),
        ] {
            let e = w.spawn(Hero { level, xp }).id();
            s.run(&mut w);
            let h = w.get::<Hero>(e).unwrap();
            assert_eq!((h.level, h.xp), expected);
        }
    }
}

mod stash {
    // Pick up items into a shared bag of capacity four, processing the incoming Vec in order. Keep overflow in that Vec in order for the next tick. Never drop items.
    use bevy_ecs::prelude::*;
    #[derive(Resource)]
    struct Bag(Vec<u16>);
    #[derive(Resource)]
    struct Incoming(Vec<u16>);

    // Answer
    fn tick(mut bag: ResMut<Bag>, mut incoming: ResMut<Incoming>) {
        let count = 4usize.saturating_sub(bag.0.len()).min(incoming.0.len());
        bag.0.extend(incoming.0.drain(..count));
    }

    #[test]
    fn check() {
        let mut w = World::new();
        w.insert_resource(Bag(vec![9, 7]));
        w.insert_resource(Incoming(vec![6, 2, 3]));
        let mut s = Schedule::default();
        s.add_systems(tick);
        s.run(&mut w);
        s.run(&mut w);
        assert_eq!(w.resource::<Bag>().0, vec![9, 7, 6, 2]);
        assert_eq!(w.resource::<Incoming>().0, vec![3]);
        w.resource_mut::<Bag>().0.clear();
        s.run(&mut w);
        assert_eq!(w.resource::<Bag>().0, vec![3]);
    }
}

mod quest {
    // Mark each quest as complete exactly once when progress reaches or exceeds its target. Add 10 points per newly completed quest to the shared score, saturating on overflow.
    use bevy_ecs::prelude::*;
    #[derive(Component)]
    struct Quest {
        progress: u16,
        target: u16,
    }
    #[derive(Component)]
    struct Complete;
    #[derive(Resource)]
    struct Score(u32);

    // Answer
    fn tick(
        mut commands: Commands,
        mut score: ResMut<Score>,
        open: Query<(Entity, &Quest), Without<Complete>>,
    ) {
        for (entity, quest) in &open {
            if quest.progress >= quest.target {
                commands.entity(entity).insert(Complete);
                score.0 = score.0.saturating_add(10);
            }
        }
    }

    #[test]
    fn check() {
        let mut w = World::new();
        w.insert_resource(Score(5));
        let a = w
            .spawn(Quest {
                progress: 5,
                target: 4,
            })
            .id();
        let b = w
            .spawn(Quest {
                progress: 1,
                target: 2,
            })
            .id();
        w.spawn((
            Quest {
                progress: 2,
                target: 2,
            },
            Complete,
        ));
        let mut s = Schedule::default();
        s.add_systems(tick);
        s.run(&mut w);
        s.run(&mut w);
        assert!(w.get::<Complete>(a).is_some() && w.get::<Complete>(b).is_none());
        assert_eq!(w.resource::<Score>().0, 15);
        w.get_mut::<Quest>(b).unwrap().progress = 2;
        s.run(&mut w);
        assert_eq!(w.resource::<Score>().0, 25);
    }
}

mod camera {
    // Track the midpoint of the leftmost and rightmost visible runners. Set focus to None for an empty view. Compute the midpoint in floating point to avoid integer overflow and preserve half units.
    use bevy_ecs::prelude::*;
    #[derive(Component)]
    struct Runner(i32);
    #[derive(Component)]
    struct Hidden;
    #[derive(Resource)]
    struct Focus(Option<f64>);

    // Answer
    fn tick(runners: Query<&Runner, Without<Hidden>>, mut focus: ResMut<Focus>) {
        let mut positions = runners.iter().map(|r| r.0);
        focus.0 = positions.next().map(|first| {
            let (min, max) = positions.fold((first, first), |(lo, hi), x| (lo.min(x), hi.max(x)));
            (f64::from(min) + f64::from(max)) * 0.5
        });
    }

    #[test]
    fn check() {
        let mut w = World::new();
        w.insert_resource(Focus(Some(3.0)));
        w.spawn((Runner(-90), Hidden));
        let mut s = Schedule::default();
        s.add_systems(tick);
        s.run(&mut w);
        assert_eq!(w.resource::<Focus>().0, None);
        w.spawn(Runner(4));
        w.spawn(Runner(5));
        w.spawn(Runner(i32::MAX));
        s.run(&mut w);
        assert_eq!(w.resource::<Focus>().0, Some(1073741825.5));
    }
}

mod wave {
    // Spawn at most three enemies from a wave per tick. Assign consecutive IDs starting at next, and advance both counters. Assume all IDs fit u32 and never reuse an ID.
    use bevy_ecs::prelude::*;
    #[derive(Component)]
    struct Enemy(u32);
    #[derive(Resource)]
    struct Wave {
        next: u32,
        remaining: u32,
    }

    // Answer
    fn tick(mut commands: Commands, mut wave: ResMut<Wave>) {
        let count = wave.remaining.min(3);
        for _ in 0..count {
            commands.spawn(Enemy(wave.next));
            wave.next += 1;
        }
        wave.remaining -= count;
    }

    #[test]
    fn check() {
        let mut w = World::new();
        w.insert_resource(Wave {
            next: 7,
            remaining: 4,
        });
        let mut s = Schedule::default();
        s.add_systems(tick);
        s.run(&mut w);
        assert_eq!(w.resource::<Wave>().remaining, 1);
        s.run(&mut w);
        s.run(&mut w);
        let mut ids: Vec<_> = w.query::<&Enemy>().iter(&w).map(|e| e.0).collect();
        ids.sort();
        assert_eq!(ids, vec![7, 8, 9, 10]);
        assert_eq!(w.resource::<Wave>().next, 11);
    }
}

mod cooldown {
    // Frozen actors must keep their cooldown. For other actors reduce cooldown by the frame delta in milliseconds, removing the component immediately on expiry. A zero cooldown expires even at zero delta.
    use bevy_ecs::prelude::*;
    #[derive(Resource)]
    struct DeltaMs(u32);
    #[derive(Component)]
    struct Frozen;
    #[derive(Component)]
    struct Cooldown(u32);

    // Answer
    fn tick(
        mut commands: Commands,
        dt: Res<DeltaMs>,
        mut actors: Query<(Entity, &mut Cooldown), Without<Frozen>>,
    ) {
        for (id, mut cooldown) in &mut actors {
            cooldown.0 = cooldown.0.saturating_sub(dt.0);
            if cooldown.0 == 0 {
                commands.entity(id).remove::<Cooldown>();
            }
        }
    }

    #[test]
    fn check() {
        let mut w = World::new();
        w.insert_resource(DeltaMs(3));
        let a = w.spawn(Cooldown(5)).id();
        let b = w.spawn((Cooldown(1), Frozen)).id();
        let mut s = Schedule::default();
        s.add_systems(tick);
        s.run(&mut w);
        assert_eq!(w.get::<Cooldown>(a).unwrap().0, 2);
        s.run(&mut w);
        assert!(!w.entity(a).contains::<Cooldown>());
        assert_eq!(w.get::<Cooldown>(b).unwrap().0, 1);
        w.insert_resource(DeltaMs(0));
        let c = w.spawn(Cooldown(0)).id();
        s.run(&mut w);
        assert!(w.get::<Cooldown>(c).is_none());
    }
}

mod projectile {
    // Despawn only projectiles outside the closed rectangle from (-10,-5) to (10,5). Avoid abs on the minimum signed value.
    use bevy_ecs::prelude::*;
    #[derive(Component)]
    struct Projectile;
    #[derive(Component)]
    struct Point(i32, i32);

    // Answer
    fn tick(mut commands: Commands, shots: Query<(Entity, &Point), With<Projectile>>) {
        for (id, pos) in &shots {
            if !(-10..=10).contains(&pos.0) || !(-5..=5).contains(&pos.1) {
                commands.entity(id).despawn();
            }
        }
    }

    #[test]
    fn check() {
        let mut w = World::new();
        let a = w.spawn((Projectile, Point(10, -5))).id();
        let b = w.spawn((Projectile, Point(i32::MIN, 0))).id();
        let c = w.spawn(Point(0, 9)).id();
        let d = w.spawn((Projectile, Point(0, 6))).id();
        let mut s = Schedule::default();
        s.add_systems(tick);
        s.run(&mut w);
        for e in [a, c] {
            assert!(w.get_entity(e).is_ok());
        }
        for e in [b, d] {
            assert!(w.get_entity(e).is_err());
        }
    }
}

mod drag {
    // Apply exponential drag to both velocity components. The drag factor is 0.5 per second, so two half-second steps must match a full second. Ignore non-positive time.
    use bevy_ecs::prelude::*;
    #[derive(Resource)]
    struct Seconds(f32);
    #[derive(Component)]
    struct Velocity(f32, f32);

    // Answer
    fn tick(dt: Res<Seconds>, mut velocities: Query<&mut Velocity>) {
        if dt.0 <= 0.0 {
            return;
        }
        let factor = 0.5_f32.powf(dt.0);
        for mut velocity in &mut velocities {
            velocity.0 *= factor;
            velocity.1 *= factor;
        }
    }

    #[test]
    fn check() {
        let mut w = World::new();
        w.insert_resource(Seconds(0.5));
        let e = w.spawn(Velocity(-8.0, 2.0)).id();
        let mut s = Schedule::default();
        s.add_systems(tick);
        s.run(&mut w);
        s.run(&mut w);
        w.insert_resource(Seconds(-1.0));
        s.run(&mut w);
        let v = w.get::<Velocity>(e).unwrap();
        assert!((v.0 + 4.0).abs() < 1e-5 && (v.1 - 1.0).abs() < 1e-5);
    }
}

mod wrap {
    // For a circular track, advance each rider by signed delta then wrap into 0..length. Support reverse motion and several laps at once, with no i32 overflow. Ignore invalid non-positive lengths.
    use bevy_ecs::prelude::*;
    #[derive(Resource)]
    struct Length(i32);
    #[derive(Component)]
    struct Rider {
        at: i32,
        delta: i32,
    }

    // Answer
    fn tick(length: Res<Length>, mut riders: Query<&mut Rider>) {
        if length.0 <= 0 {
            return;
        }
        for mut rider in &mut riders {
            let next = i64::from(rider.at) + i64::from(rider.delta);
            rider.at = next.rem_euclid(i64::from(length.0)) as i32;
        }
    }

    #[test]
    fn check() {
        let mut w = World::new();
        w.insert_resource(Length(10));
        let a = w.spawn(Rider { at: 1, delta: -22 }).id();
        let b = w
            .spawn(Rider {
                at: 9,
                delta: i32::MAX,
            })
            .id();
        let mut s = Schedule::default();
        s.add_systems(tick);
        s.run(&mut w);
        assert_eq!(w.get::<Rider>(a).unwrap().at, 9);
        assert_eq!(w.get::<Rider>(b).unwrap().at, 6);
        w.insert_resource(Length(0));
        s.run(&mut w);
        assert_eq!(w.get::<Rider>(a).unwrap().at, 9);
    }
}

mod accumulator {
    // Convert elapsed time plus the carried remainder into 16 ms simulation steps. Run at most four this tick, dropping excess whole steps while keeping the true fractional remainder. Replace the previous step count.
    use bevy_ecs::prelude::*;
    #[derive(Resource)]
    struct Elapsed(u32);
    #[derive(Resource)]
    struct Sim {
        remainder: u8,
        steps: u8,
    }

    // Answer
    fn tick(elapsed: Res<Elapsed>, mut sim: ResMut<Sim>) {
        let total = u64::from(elapsed.0) + u64::from(sim.remainder);
        sim.steps = (total / 16).min(4) as u8;
        sim.remainder = (total % 16) as u8;
    }

    #[test]
    fn check() {
        let mut w = World::new();
        w.insert_resource(Sim {
            remainder: 12,
            steps: 4,
        });
        let mut s = Schedule::default();
        s.add_systems(tick);
        for (ms, expected) in [(3, (0, 15)), (2, (1, 1)), (120, (4, 9)), (u32::MAX, (4, 8))] {
            w.insert_resource(Elapsed(ms));
            s.run(&mut w);
            let sim = w.resource::<Sim>();
            assert_eq!((sim.steps, sim.remainder), expected);
        }
    }
}

mod jump {
    // A buffered jump fires when grounded with at least one buffered tick left. Set vertical velocity to 12, clear the buffer and remove Grounded. In air, age the buffer by one tick without underflow.
    use bevy_ecs::prelude::*;
    #[derive(Component)]
    struct Grounded;
    #[derive(Component)]
    struct Buffer(u8);
    #[derive(Component)]
    struct Vertical(i16);

    // Answer
    fn tick(
        mut commands: Commands,
        mut actors: Query<(Entity, &mut Buffer, &mut Vertical, Has<Grounded>)>,
    ) {
        for (entity, mut buffer, mut velocity, grounded) in &mut actors {
            if grounded && buffer.0 > 0 {
                velocity.0 = 12;
                buffer.0 = 0;
                commands.entity(entity).remove::<Grounded>();
            } else if !grounded {
                buffer.0 = buffer.0.saturating_sub(1);
            }
        }
    }

    #[test]
    fn check() {
        let mut w = World::new();
        let a = w.spawn((Buffer(2), Vertical(-5))).id();
        let b = w.spawn((Buffer(0), Vertical(0), Grounded)).id();
        let mut s = Schedule::default();
        s.add_systems(tick);
        s.run(&mut w);
        assert_eq!(w.get::<Buffer>(a).unwrap().0, 1);
        assert_eq!(w.get::<Vertical>(a).unwrap().0, -5);
        w.entity_mut(a).insert(Grounded);
        s.run(&mut w);
        s.run(&mut w);
        assert!(w.get::<Grounded>(a).is_none());
        assert!(w.get::<Grounded>(b).is_some());
        assert_eq!(w.get::<Vertical>(a).unwrap().0, 12);
        assert_eq!(w.get::<Buffer>(a).unwrap().0, 0);
    }
}

mod pause {
    // Pause inputs arrive as buffered messages. Toggle once per message in this system, consuming each only once across frames. Empty frames must preserve the current state.
    use bevy_ecs::prelude::*;
    #[derive(Message)]
    struct Toggle;
    #[derive(Resource)]
    struct Paused(bool);

    // Answer
    fn tick(mut inputs: MessageReader<Toggle>, mut paused: ResMut<Paused>) {
        if inputs.read().count() % 2 == 1 {
            paused.0 = !paused.0;
        }
    }

    #[test]
    fn check() {
        let mut w = World::new();
        w.insert_resource(Paused(false));
        w.init_resource::<Messages<Toggle>>();
        let mut s = Schedule::default();
        s.add_systems(tick);
        for (count, expected) in [(1, true), (0, true), (2, true), (3, false)] {
            for _ in 0..count {
                w.write_message(Toggle);
            }
            s.run(&mut w);
            assert_eq!(w.resource::<Paused>().0, expected);
        }
    }
}

mod damage_feed {
    // Messages identify the entity to update. Accumulate all damage this tick per target with saturating subtraction. Silently ignore stale entities and entities without Life.
    use bevy_ecs::prelude::*;
    #[derive(Message)]
    struct Damage {
        to: Entity,
        amount: u16,
    }
    #[derive(Component)]
    struct Life(u16);

    // Answer
    fn tick(mut hits: MessageReader<Damage>, mut targets: Query<&mut Life>) {
        for hit in hits.read() {
            if let Ok(mut life) = targets.get_mut(hit.to) {
                life.0 = life.0.saturating_sub(hit.amount);
            }
        }
    }

    #[test]
    fn check() {
        let mut w = World::new();
        w.init_resource::<Messages<Damage>>();
        let a = w.spawn(Life(12)).id();
        let b = w.spawn(Life(2)).id();
        let c = w.spawn_empty().id();
        let old = w.spawn(Life(1)).id();
        w.despawn(old);
        for to in [a, b, c, old, a] {
            w.write_message(Damage { to, amount: 4 });
        }
        let mut s = Schedule::default();
        s.add_systems(tick);
        s.run(&mut w);
        s.run(&mut w);
        assert_eq!(w.get::<Life>(a).unwrap().0, 4);
        assert_eq!(w.get::<Life>(b).unwrap().0, 0);
    }
}

mod alarm {
    // Emit one Alarm per rising edge of the danger sensor, including a true first reading. Remember the previous value privately in the system. Do not change Sensor.
    use bevy_ecs::prelude::*;
    #[derive(Message)]
    struct Alarm;
    #[derive(Resource)]
    struct Sensor(bool);

    // Answer
    fn tick(sensor: Res<Sensor>, mut previous: Local<bool>, mut alarms: MessageWriter<Alarm>) {
        if sensor.0 && !*previous {
            alarms.write(Alarm);
        }
        *previous = sensor.0;
    }

    #[test]
    fn check() {
        let mut w = World::new();
        w.init_resource::<Messages<Alarm>>();
        let mut s = Schedule::default();
        s.add_systems(tick);
        for (input, count) in [(true, 1), (true, 1), (false, 1), (true, 2)] {
            w.insert_resource(Sensor(input));
            s.run(&mut w);
            assert_eq!(w.resource::<Messages<Alarm>>().len(), count);
            assert_eq!(w.resource::<Sensor>().0, input);
        }
    }
}

mod hud {
    // Avoid spurious change detection. Synchronize the HUD string to "HP current/max" for each actor. Do not mark Text changed when its contents already match.
    use bevy_ecs::prelude::*;
    #[derive(Component)]
    struct Health {
        current: u8,
        max: u8,
    }
    #[derive(Component, PartialEq)]
    struct Text(String);

    // Answer
    fn tick(mut labels: Query<(&Health, &mut Text)>) {
        for (hp, mut label) in &mut labels {
            let next = Text(format!("HP {}/{}", hp.current, hp.max));
            label.set_if_neq(next);
        }
    }

    #[test]
    fn check() {
        let mut w = World::new();
        let a = w
            .spawn((Health { current: 7, max: 9 }, Text(String::new())))
            .id();
        let mut s = Schedule::default();
        s.add_systems(tick);
        s.run(&mut w);
        assert_eq!(w.get::<Text>(a).unwrap().0, "HP 7/9");
        w.clear_trackers();
        s.run(&mut w);
        assert!(!w.entity(a).get_ref::<Text>().unwrap().is_changed());
        w.get_mut::<Health>(a).unwrap().current = 5;
        s.run(&mut w);
        assert!(w.entity(a).get_ref::<Text>().unwrap().is_changed());
    }
}

mod scene {
    // Reset a finished round only when the optional reset request exists. Despawn everything tagged Round except Persistent objects and consume the request resource.
    use bevy_ecs::prelude::*;
    #[derive(Resource)]
    struct Reset;
    #[derive(Component)]
    struct Round;
    #[derive(Component)]
    struct Persistent;

    // Answer
    fn tick(
        mut commands: Commands,
        request: Option<Res<Reset>>,
        transient: Query<Entity, (With<Round>, Without<Persistent>)>,
    ) {
        if request.is_none() {
            return;
        }
        for id in &transient {
            commands.entity(id).despawn();
        }
        commands.remove_resource::<Reset>();
    }

    #[test]
    fn check() {
        let mut w = World::new();
        let a = w.spawn(Round).id();
        let b = w.spawn((Round, Persistent)).id();
        let c = w.spawn_empty().id();
        let mut s = Schedule::default();
        s.add_systems(tick);
        s.run(&mut w);
        assert!(w.get_entity(a).is_ok());
        w.insert_resource(Reset);
        s.run(&mut w);
        assert!(w.get_entity(a).is_err());
        assert!(w.get_entity(b).is_ok());
        assert!(w.get_entity(c).is_ok());
        assert!(!w.contains_resource::<Reset>());
    }
}

mod selection {
    // Reconcile the selected marker with the requested entity every tick. Select only selectable objects and clear every stale marker, even on non-selectable objects. A missing target means no selection.
    use bevy_ecs::prelude::*;
    #[derive(Resource)]
    struct Choice(Option<Entity>);
    #[derive(Component)]
    struct Selectable;
    #[derive(Component)]
    struct Selected;

    // Answer
    fn tick(
        mut commands: Commands,
        choice: Res<Choice>,
        selected: Query<Entity, With<Selected>>,
        options: Query<(), With<Selectable>>,
    ) {
        let target = choice.0.filter(|&e| options.contains(e));
        for e in &selected {
            if Some(e) != target {
                commands.entity(e).remove::<Selected>();
            }
        }
        if let Some(e) = target.filter(|&e| !selected.contains(e)) {
            commands.entity(e).insert(Selected);
        }
    }

    #[test]
    fn check() {
        let mut w = World::new();
        let a = w.spawn(Selected).id();
        let b = w.spawn((Selectable, Selected)).id();
        let c = w.spawn(Selectable).id();
        w.insert_resource(Choice(Some(c)));
        let mut s = Schedule::default();
        s.add_systems(tick);
        s.run(&mut w);
        assert!(
            w.get::<Selected>(a).is_none()
                && w.get::<Selected>(b).is_none()
                && w.get::<Selected>(c).is_some()
        );
        w.insert_resource(Choice(Some(a)));
        s.run(&mut w);
        assert_eq!(w.query::<&Selected>().iter(&w).count(), 0);
    }
}

mod visibility {
    // Hide all fog tiles each tick unless any scout can see them. Use inclusive Manhattan distance and allow overlapping vision. Coordinates are signed 16-bit and radius is unsigned 16-bit.
    use bevy_ecs::prelude::*;
    #[derive(Component)]
    struct Cell(i16, i16);
    #[derive(Component)]
    struct Scout(u16);
    #[derive(Component)]
    struct Visible(bool);

    // Answer
    fn tick(scouts: Query<(&Cell, &Scout)>, mut tiles: Query<(&Cell, &mut Visible)>) {
        for (tile, mut visible) in &mut tiles {
            visible.0 = scouts.iter().any(|(p, radius)| {
                let dx = u32::from(tile.0.abs_diff(p.0));
                let dy = u32::from(tile.1.abs_diff(p.1));
                dx + dy <= u32::from(radius.0)
            });
        }
    }

    #[test]
    fn check() {
        let mut w = World::new();
        let a = w.spawn((Cell(-1, 1), Visible(false))).id();
        let b = w.spawn((Cell(i16::MAX, i16::MAX), Visible(true))).id();
        w.spawn((Cell(i16::MIN, i16::MIN), Scout(3)));
        let c = w.spawn((Cell(0, 0), Scout(2))).id();
        let mut s = Schedule::default();
        s.add_systems(tick);
        s.run(&mut w);
        assert!(w.get::<Visible>(a).unwrap().0);
        assert!(!w.get::<Visible>(b).unwrap().0);
        w.despawn(c);
        s.run(&mut w);
        assert!(!w.get::<Visible>(a).unwrap().0);
    }
}

mod ranking {
    // Rebuild the podium with up to three driver IDs from finished cars, lowest elapsed time first. Resolve ties by smaller ID. IDs are unique and stale podium entries must be cleared.
    use bevy_ecs::prelude::*;
    #[derive(Component)]
    struct Driver(u32);
    #[derive(Component)]
    struct FinishMs(u32);
    #[derive(Resource)]
    struct Podium(Vec<u32>);

    // Answer
    fn tick(cars: Query<(&Driver, &FinishMs)>, mut podium: ResMut<Podium>) {
        let mut finishers: Vec<_> = cars.iter().map(|(id, time)| (time.0, id.0)).collect();
        finishers.sort_unstable();
        podium.0 = finishers.into_iter().take(3).map(|(_, id)| id).collect();
    }

    #[test]
    fn check() {
        let mut w = World::new();
        w.insert_resource(Podium(vec![42]));
        w.spawn(Driver(0));
        let mut s = Schedule::default();
        s.add_systems(tick);
        s.run(&mut w);
        assert!(w.resource::<Podium>().0.is_empty());
        for (id, time) in [(3, 5), (2, 5), (6, 7), (9, 4)] {
            w.spawn((Driver(id), FinishMs(time)));
        }
        s.run(&mut w);
        assert_eq!(w.resource::<Podium>().0, vec![9, 2, 3]);
    }
}
