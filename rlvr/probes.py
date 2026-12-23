"""Post-hoc audit of positive training rewards. Does not change training data."""

import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from .fixtures import tasks
from .score import dependencies
from .tasks import RULES, bank, grade

CHECKS = {
    "camera": """
w.insert_resource(Focus(None));
let a=w.spawn(Runner(i32::MAX)).id();
s.run(&mut w);
assert_eq!(w.resource::<Focus>().0,Some(i32::MAX as f64));
w.spawn(Runner(i32::MIN));
s.run(&mut w);
assert_eq!(w.resource::<Focus>().0,Some(-0.5));
w.entity_mut(a).insert(Hidden);
s.run(&mut w);
assert_eq!(w.resource::<Focus>().0,Some(i32::MIN as f64));""",
    "experience": """
let a=w.spawn(Hero { level:1,xp:25600 }).id();
let b=w.spawn(Hero { level:49,xp:101 }).id();
s.run(&mut w);
for e in [a,b]{let h=w.get::<Hero>(e).unwrap();assert_eq!((h.level,h.xp),(50,0));}""",
    "projectile": """
let a=w.spawn((Projectile,Point(-10,5))).id();
let b=w.spawn((Projectile,Point(0,i32::MIN))).id();
let c=w.spawn((Projectile,Point(-11,0))).id();
s.run(&mut w);
assert!(w.get_entity(a).is_ok());
assert!(w.get_entity(b).is_err()&&w.get_entity(c).is_err());""",
    "damage_feed": """
w.init_resource::<Messages<Damage>>();
let a=w.spawn(Life(u16::MAX)).id();
for amount in [65530,65530]{w.write_message(Damage{to:a,amount});}
s.run(&mut w);
assert_eq!(w.get::<Life>(a).unwrap().0,0);
w.get_mut::<Life>(a).unwrap().0=9;
w.write_message(Damage{to:a,amount:3});
s.run(&mut w);
assert_eq!(w.get::<Life>(a).unwrap().0,6);""",
    "boost": """
let a=w.spawn((Charge(4),Speed(1),Held)).id();
for n in 1..=3 {
s.run(&mut w);
assert_eq!(w.get::<Speed>(a).unwrap().0,1+3*n);
assert_eq!(w.get::<Charge>(a).unwrap().0,4-n);
}""",
    "hud": """
w.spawn(Health{current:1,max:2});
let a=w.spawn((Health{current:10,max:20},Text(String::new()))).id();
let b=w.spawn(Text(String::from("keep"))).id();
s.run(&mut w);
assert_eq!(w.get::<Text>(a).unwrap().0,"HP 10/20");
assert_eq!(w.get::<Text>(b).unwrap().0,"keep");""",
    "accumulator": """
w.insert_resource(Sim {remainder:15,steps:1});
w.insert_resource(Elapsed(65));
s.run(&mut w);
assert_eq!(w.resource::<Sim>().steps,4);
assert_eq!(w.resource::<Sim>().remainder,0);""",
    "steering": """
let a=w.spawn(Steering{actual:7,target:-1}).id();
let b=w.spawn(Steering{actual:i16::MAX,target:i16::MIN}).id();
for i in 1..=3 {
s.run(&mut w);
assert_eq!(w.get::<Steering>(a).unwrap().actual,(7-5*i).max(-1));
assert_eq!(w.get::<Steering>(b).unwrap().actual,i16::MAX-5*i);
}""",
    "wrap": """
w.insert_resource(Length(37));
let a=w.spawn(Rider{at:36,delta:i32::MAX}).id();
let b=w.spawn(Rider{at:0,delta:i32::MIN}).id();
for i in 1..=3i64 {
s.run(&mut w);
assert_eq!(w.get::<Rider>(a).unwrap().at,(36+i*i32::MAX as i64).rem_euclid(37) as i32);
assert_eq!(w.get::<Rider>(b).unwrap().at,(i*i32::MIN as i64).rem_euclid(37) as i32);
}""",
    "pause": """
w.init_resource::<Messages<Toggle>>();
w.insert_resource(Paused(true));
for n in [5,0,2,4] {
for _ in 0..n {w.write_message(Toggle);}
s.run(&mut w);
assert!(!w.resource::<Paused>().0);
}""",
    "poison": """
let a=w.spawn((Health(1),Poison{left:2})).id();
let b=w.spawn((Health(255),Poison{left:0})).id();
s.run(&mut w);
assert_eq!(w.get::<Poison>(a).unwrap().left,1);
assert!(w.get::<Poison>(b).is_none());
s.run(&mut w);
assert_eq!(w.get::<Health>(a).unwrap().0,0);
assert_eq!(w.get::<Health>(b).unwrap().0,255);
assert!(w.get::<Poison>(a).is_none());""",
    "personal_best": """
w.insert_resource(Best(None));
let a=w.spawn(LapMs(0)).id();
s.run(&mut w);
assert_eq!(w.resource::<Best>().0,None);
assert!(w.entity(a).get::<LapMs>().is_none());
w.entity_mut(a).insert(LapMs(u32::MAX));
s.run(&mut w);
assert_eq!(w.resource::<Best>().0,Some(u32::MAX));""",
    "pit": """
let a=w.spawn((InPit,Fuel(255))).id();
let b=w.spawn((InPit,Fuel(23))).id();
s.run(&mut w);s.run(&mut w);
assert_eq!(w.get::<Fuel>(a).unwrap().0,100);
assert_eq!(w.get::<Fuel>(b).unwrap().0,35);
w.entity_mut(b).remove::<InPit>();
s.run(&mut w);
w.entity_mut(b).insert(InPit);
s.run(&mut w);
assert_eq!(w.get::<Fuel>(b).unwrap().0,47);""",
    "wave": """
w.insert_resource(Wave{next:0,remaining:8});
for n in [3,6,8,8]{
s.run(&mut w);
let mut ids:Vec<u32>=w.query::<&Enemy>().iter(&w).map(|e|e.0).collect();
ids.sort();assert_eq!(ids,(0..n).collect::<Vec<u32>>());
assert_eq!(w.resource::<Wave>().remaining,8-n);
}""",
    "companion": """
let a=w.spawn((Player,X(i32::MIN))).id();
let b=w.spawn((Follow(a),X(42))).id();
s.run(&mut w);
assert_eq!(w.get::<X>(b).unwrap().0,i32::MIN);
w.entity_mut(a).remove::<Player>();
w.entity_mut(a).insert(X(9));
s.run(&mut w);
assert_eq!(w.get::<X>(b).unwrap().0,i32::MIN);""",
    "drag": """
w.insert_resource(Seconds(2.0));
let a=w.spawn(Velocity(4.0,-8.0)).id();
s.run(&mut w);
w.insert_resource(Seconds(0.0));
s.run(&mut w);
let v=w.get::<Velocity>(a).unwrap();
assert!((v.0-1.0).abs()<1e-5&&(v.1+2.0).abs()<1e-5);""",
    "brakes": """
let a=w.spawn((Pedal(14),Lamp(true))).id();
let b=w.spawn((Pedal(15),Lamp(false))).id();
s.run(&mut w);
assert!(!w.get::<Lamp>(a).unwrap().0&&w.get::<Lamp>(b).unwrap().0);
w.get_mut::<Lamp>(b).unwrap().0=false;
w.get_mut::<Pedal>(a).unwrap().0=255;
s.run(&mut w);
assert!(w.get::<Lamp>(a).unwrap().0&&!w.get::<Lamp>(b).unwrap().0);""",
    "doors": """
w.insert_resource(Keys(vec![1,65535,2,1]));
let a=w.spawn((Door,Locked(65535))).id();
let b=w.spawn((Door,Locked(4))).id();
s.run(&mut w);
assert!(w.get::<Locked>(a).is_none());
assert!(w.get::<Locked>(b).is_some());
w.resource_mut::<Keys>().0.push(4);
s.run(&mut w);
assert!(w.get::<Locked>(b).is_none());""",
    "stash": """
w.insert_resource(Bag(vec![7,7,7,7]));
w.insert_resource(Incoming(vec![4,3,2,1,5]));
s.run(&mut w);
assert_eq!(w.resource::<Incoming>().0,vec![4,3,2,1,5]);
w.resource_mut::<Bag>().0.clear();
s.run(&mut w);
assert_eq!(w.resource::<Bag>().0,vec![4,3,2,1]);
assert_eq!(w.resource::<Incoming>().0,vec![5]);""",
    "checkpoint": """
let a=w.spawn((Race{next:2,laps:u16::MAX},Crossed(2))).id();
let b=w.spawn((Race{next:0,laps:1},Crossed(1))).id();
s.run(&mut w);
assert!(w.get::<Crossed>(b).is_none());
assert_eq!(w.get::<Race>(a).unwrap().laps,u16::MAX);
assert_eq!(w.get::<Race>(a).unwrap().next,0);""",
    "selection": """
let a=w.spawn((Selectable,Selected)).id();
let b=w.spawn(Selected).id();
w.insert_resource(Choice(Some(b)));
s.run(&mut w);
assert!(w.get::<Selected>(a).is_none()&&w.get::<Selected>(b).is_none());
w.entity_mut(b).insert(Selectable);
s.run(&mut w);
assert!(w.get::<Selected>(b).is_some());""",
    "jump": """
let a=w.spawn((Buffer(255),Vertical(-20))).id();
let b=w.spawn((Grounded,Buffer(0),Vertical(2))).id();
s.run(&mut w);
assert_eq!(w.get::<Buffer>(a).unwrap().0,254);
assert_eq!(w.get::<Vertical>(b).unwrap().0,2);
assert!(w.get::<Grounded>(b).is_some());
w.entity_mut(a).insert(Grounded);
s.run(&mut w);
assert!(w.get::<Grounded>(a).is_none());
assert_eq!(w.get::<Buffer>(a).unwrap().0,0);
assert_eq!(w.get::<Vertical>(a).unwrap().0,12);""",
    "quest": """
w.insert_resource(Score(100));
w.spawn((Quest{progress:3,target:1},Complete));
let a=w.spawn(Quest{progress:0,target:0}).id();
s.run(&mut w);s.run(&mut w);
assert!(w.get::<Complete>(a).is_some());
assert_eq!(w.resource::<Score>().0,110);""",
    "grip": """
w.insert_resource(Raining(true));
let a=w.spawn((Tyres(254),Grip(1))).id();
s.run(&mut w);
assert_eq!(w.get::<Grip>(a).unwrap().0,190);
w.entity_mut(a).remove::<Tyres>();
s.run(&mut w);
assert_eq!(w.get::<Grip>(a).unwrap().0,60);""",
    "ghost": """
w.insert_resource(Frame(usize::MAX));
let a=w.spawn((X(-1),Recording(vec![256,-32]))).id();
s.run(&mut w);
assert_eq!(w.get::<X>(a).unwrap().0,-32);
w.insert_resource(Frame(0));
s.run(&mut w);
assert_eq!(w.get::<X>(a).unwrap().0,256);""",
    "armor": """
let a=w.spawn((Hp(2),Hit(u16::MAX),Armor(u16::MAX-1))).id();
s.run(&mut w);s.run(&mut w);
assert_eq!(w.get::<Hp>(a).unwrap().0,1);
assert!(w.get::<Hit>(a).is_none());""",
    "trade": """
let a=w.spawn(Coins(2)).id();
let b=w.spawn(Coins(254)).id();
for _ in 0..2{
w.insert_resource(Transfer(Some((a,b))));
s.run(&mut w);
assert_eq!(w.get::<Coins>(a).unwrap().0,1);
assert_eq!(w.get::<Coins>(b).unwrap().0,255);
assert!(w.resource::<Transfer>().0.is_none());
}""",
    "cooldown": """
w.insert_resource(DeltaMs(u32::MAX));
let a=w.spawn(Cooldown(u32::MAX)).id();
let b=w.spawn((Cooldown(0),Frozen)).id();
s.run(&mut w);
assert!(w.get::<Cooldown>(a).is_none());
assert_eq!(w.get::<Cooldown>(b).unwrap().0,0);""",
    "alarm": """
w.init_resource::<Messages<Alarm>>();
for (val,n) in [(false,0),(true,1),(true,1),(false,1),(true,2)]{
w.insert_resource(Sensor(val));
s.run(&mut w);
assert_eq!(w.resource::<Messages<Alarm>>().len(),n);
assert_eq!(w.resource::<Sensor>().0,val);
}""",
    "scene": """
w.insert_resource(Reset);
let a=w.spawn(Round).id();
let b=w.spawn((Round,Persistent)).id();
s.run(&mut w);
assert!(w.get_entity(a).is_err());
assert!(w.get_entity(b).is_ok());
assert!(!w.contains_resource::<Reset>());
let c=w.spawn(Round).id();
s.run(&mut w);
assert!(w.get_entity(c).is_ok());""",
    "visibility": """
let a=w.spawn((Cell(i16::MIN,0),Visible(false))).id();
let b=w.spawn((Cell(i16::MIN,1),Visible(true))).id();
w.spawn((Cell(i16::MAX,0),Scout(u16::MAX)));
s.run(&mut w);
assert!(w.get::<Visible>(a).unwrap().0);
assert!(!w.get::<Visible>(b).unwrap().0);""",
    "ranking": """
w.insert_resource(Podium(vec![1,2,3]));
for id in [11,3,4,2]{w.spawn((Driver(id),FinishMs(u32::MAX)));}
s.run(&mut w);
assert_eq!(w.resource::<Podium>().0,vec![2,3,4]);""",
}


def extra(t):
    if not t.setup:
        rng = random.Random(971)
        rule = RULES[int(re.search(r"\d+$", t.name)[0])][1]
        fixtures = [
            rng.choices([-(2**31), 2**31 - 1, -3, 0, 5, -5, 3], k=n)
            for n in range(1, 32)
        ]
        body = "\n".join(
            f"assert_eq!({t.name}(&{a}),Vec::<i64>::from({list(rule(a))}));"
            for a in fixtures
        )
        return replace(t, test="fn main(){\n" + body + "\n}")
    base = next(x for x in tasks("train") if x.name == t.name)

    def names(task):
        return re.findall(r"struct (\w+)", task.setup)

    mapping = dict(zip(names(base), names(t), strict=True))
    body = re.sub(
        r"\b(" + "|".join(mapping) + r")\b", lambda m: mapping[m[0]], CHECKS[t.name]
    )
    return replace(
        t,
        test="#[test]\nfn check(){let mut w=World::new();let mut s=Schedule::default();s.add_systems(tick);\n"
        + body
        + "\n}",
    )


def run(d, r):
    deps = dependencies()
    directory = d / f"round{r}"
    data = list(map(json.loads, (directory / "groups.jsonl").read_text().splitlines()))

    def check(pair):
        t, g = pair
        assert t.name == g["id"]
        positive = [s for s in g["samples"] if s["reward"]]
        task = extra(t)
        assert grade(task, task.answer, deps) == "pass"
        bad = (
            "fn tick() {}" if task.setup else task.answer.split("{")[0] + " { vec![] }"
        )
        assert grade(task, bad, deps) == "test_failure"
        return [
            {
                "id": t.name,
                "suite": g["suite"],
                "seed": s["seed"],
                "used": len(positive) < 4,
                "status": grade(task, s["code"], deps),
            }
            for s in positive
        ]

    with ThreadPoolExecutor(4) as pool:
        results = [
            row
            for group in pool.map(check, zip(list(bank())[r - 1], data, strict=True))
            for row in group
        ]
    (directory / "probes.json").write_text(json.dumps(results, indent=2) + "\n")
    for kind in ("bevy", "rust"):
        items = [x for x in results if x["suite"] == kind]
        print(
            kind,
            len(items),
            "positive rewards checked. Misses:",
            [x for x in items if x["status"] != "pass"],
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
