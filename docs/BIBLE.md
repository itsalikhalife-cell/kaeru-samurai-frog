# KAERU 蛙侍: story, world and look

A 98-second short. A tiny frog samurai guards a steaming bowl of ramen from giant chopsticks.
Everything is code: Blender 5.1 (Cycles) driven by Python for picture, numpy for sound. No image/video/audio generation models, no downloaded assets.

**Tone:** played completely straight, like a Kurosawa duel, which is what makes it funny. Pixar-grade appeal, food-commercial macro photography, anime timing.
The comedy comes from sincerity (his war cry is one small "kero"), never from winking.

**Logline:** At a rain-lashed ramen counter, a monk-calm frog sits on a slice of narutomaki like a lily pad. Two colossal chopsticks come down out of the dark.
He fights them, loses, drowns in golden broth, returns, and ends it with one cut. Then he slurps a noodle: it was *his* ramen all along. Then the fork arrives.

## World and geography (units: 1 = 1 cm)
* Origin = centre of the bowl on the counter top (z=0). +Z up.
* **-Y = the diner's side = the enemy.** Dark room, cool rain-streaked window with teal/magenta neon bokeh. The chopsticks always come from up there. The hand holding them is never seen.
* **+Y = the kitchen side = home.** Warm: red paper lantern (akachochin, ラーメン), noren, shelves, amber bokeh.
* Shots facing +Y look warm and safe; shots facing -Y look cold and dangerous. That is the colour script.
* Bowl: lip centre-line radius 10.3, lip top z 8.2. Broth surface z 6.7, radius 9.45.
* Hero **narutomaki pad** floats at (0,-3.4), radius 2.35, top z 7.02. The frog's home: pos (0,-3.3,7.02), yaw 0 (facing -Y, the enemy).
* The front half of the bowl (y<-1) is open "pond": golden broth, oil droplets, a few floating scallion rings, the pad. The back half is "mountains": noodle nest around (0,1), scallion mound (0,2.6), chashu fan left (-5.2,1.2), jammy egg halves right (5.2,0.6) and (4.2,3.8), menma (2.6,5.6), second narutomaki leaning at (-2.6,4.6), nori sheets standing at the back rim (-3,7.2)..(1.5,7.8) like castle walls.
* Frog is 3.4 tall. Chopsticks are 30 long, 1.25 thick at the top, 0.5 at the tip: to him, telegraph poles.

## Look
* 2.39:1, 24 fps, 180° shutter. Path-traced Cycles, AgX "Medium High Contrast".
* Macro lensing: shallow focus, oval anamorphic bokeh (camera dof aperture_ratio 1.6), warm practicals, strong cool rim light separating the frog from the background.
* Everything edible looks *wet and delicious*: subsurface, clear coats, tiny speculars, oil rings on the broth.
* Palette: broth amber #C8791E, lantern vermilion #D8391B, frog green #4C9A2A, porcelain cream #EFE3CB, indigo #1E2A55, night teal #0F3B46, neon magenta #C2367A, ink black #0B0A0C, gold #D9A441.

## The hero
Tiny tree-frog ronin. Huge golden eyes with horizontal pupils, on top of a wide head; tiny body; wet, luminous skin, cream belly. A vermilion hachimaki (headband) with two long tails that dance in every shot. Nori-black lacquer lamellar armour laced in vermilion cord with gold trim. His clan crest (mon) is the **narutomaki spiral**. A katana almost as long as he is tall. Default expression: heavy-lidded stoicism.

## The enemy
Black urushi-lacquer chopsticks, vermilion lower third, gold crane-feather / cloud maki-e flecks, worn tips. They move like one huge animal: they hover, tilt, *think*, clack their tips together before attacking (KA-KLAK).

## Shots (24 fps; 12 frames = 1 beat at 120 BPM; every cut lands on a beat)
| id | start | dur | mood | what happens |
|---|---|---|---|---|
| s01 | 0 | 120 | calm | **Golden sea.** Fade up from black. A helicopter shot over an ocean at dawn: camera skims 0.7 cm above the broth, oil droplets glinting, mist, the egg yolk a rising sun, noodles a mountain range. We should not know it is soup yet. |
| s02 | 120 | 192 | calm | **The bowl.** Crane up and back out of the "mountains" to reveal the whole bowl on the night counter, steam, lantern, rain. A tiny figure sits on the pad. Title 蛙侍 / KAERU is brushed in (added in post; leave clean dark space on the LEFT third from f80). |
| s03 | 312 | 144 | calm | **Stillness.** Slow push on the meditating frog, eyes closed, throat gently pulsing, headband tails drifting in steam. f60: a drop falls from above, *plip*, a ring crosses the pond, the pad bobs. He does not flinch. |
| s04 | 456 | 48 | dread | **Tremor.** Macro on the broth beside the pad: his upside-down reflection. THUMP f0, THUMP f24: concentric rings shatter it (Jurassic Park glass). In the reflection two huge dark poles slide in overhead. |
| s05 | 504 | 48 | dread | **The eye.** Extreme close-up, closed lid. f22 it snaps open: molten gold iris, horizontal pupil contracts. Two chopsticks are reflected in it. |
| s06 | 552 | 144 | threat | **Descent.** Low, wide, from behind the frog, looking up into the cold dark. He rises to his feet as two colossal chopsticks come down through the steam and neon. They clack at f72 and f96, then spread like jaws at f120. Scale! |
| s07 | 696 | 96 | threat | **The draw.** Frontal medium close-up, iai stance, tails whipping. f20 thumb pops the guard. f34-46 the blade comes out in one arc, a glint runs up it. Holds kamae. f66: opens his mouth, and out comes one tiny "kero." Beat. Dead serious. |
| s08 | 792 | 72 | fight | **First strike.** Side wide. f12 the chopsticks slam into the pad; it flips, broth explodes; he is already in the air, somersaulting; lands on the rim f48 and skids. Whip-pan with him. |
| s09 | 864 | 120 | fight | **Rim run.** Tracking shot: he sprints along the porcelain rim, a chopstick stabbing down just behind him on f12, f36, f60, f84 (porcelain sparks, splashes). f96 he slides under a sideways sweep. |
| s10 | 984 | 72 | fight | **Parry.** Close. Chopstick tips jab; parry f12, f24, f36; f48 blade and stick lock, sparks grinding, he is driven backwards, feet skidding, teeth gritted. |
| s11 | 1056 | 120 | fight | **Up the stick.** He vaults onto the chopstick and sprints up it like a bridge into the sky, the glowing bowl falling away far below. f60 hurdles the second stick's sweep. f100 launches off the top, blade overhead. |
| s12 | 1176 | 120 | fight | **Bullet time.** Time nearly stops. He twists horizontally between the two sticks as they snap shut, blade ringing a ring of sparks, droplets hanging like glass. Camera orbits 200°. f100 time slams back: SNAP. |
| s13 | 1296 | 96 | fight | **Caught.** Pinched round the belly. Cheeks balloon, eyes bulge, feet dangle. The katana slips from his hand, falls f36. They lift him, consider him. "…kero." f66 flick: he drops out of frame. Splash f84. |
| s14 | 1392 | 72 | threat | **The theft.** Wide, low. The chopsticks plunge into the nest and heave up a great curtain of noodles, broth streaming, steam billowing. They have won. |
| s15 | 1464 | 120 | deep | **The deep.** Under the broth: golden murk, god rays, noodles swaying like kelp, bubbles. He sinks, limp. The katana sinks past, glinting. f72 his eyes open. f96 his hand closes on the hilt. |
| s16 | 1584 | 96 | heroic | **Breach.** The surface erupts. He rises out of a column of broth in slow motion, backlit, haloed by the lantern like a red moon, droplets everywhere, blade going up. |
| s17 | 1680 | 48 | ink | **The cut.** Two frames of white. Then 2D: black ink on washi, red sun, silhouettes frozen, one brushstroke through everything. Total silence. |
| s18 | 1728 | 168 | victory | **Sheathe.** He lands on the rim in the foreground, facing us, crouched. Behind him, out of focus, the chopsticks hang frozen with their noodles. He rises, flicks the blade, slides it home. f96 *click*. The sticks slide apart along a perfect diagonal and fall; the noodles crash back; broth erupts behind him. He never looks round. |
| s19 | 1896 | 144 | calm | **Itadakimasu.** Back on the pad. Severed tips lean on the rim. He bows to the bowl, picks up one noodle, and slurps it: it whips up his chin, cheeks full, eyes happy crescents. |
| s20 | 2040 | 120 | fork | **The fork.** Mid-slurp. A long metallic ring. Cold light crosses his face. He stops. Eyes slide up. Behind him an immense steel FORK descends, gleaming. He looks into the lens, deadpan. The noodle goes in: *thp.* His hand finds the hilt. Smash to black. |
| s21 | 2160 | 192 | ink | **End card.** つづく brushed in, red seal, "TO BE CONTINUED". A little ink frog lands on the last stroke, says "kero", and dives into the black. |

Total 2352 frames = 98.0 s. The timing that counts is `src/kaeru/timeline.py`.

## Sound
120 BPM from s08 to s17 (12 frames per beat). Before that, free and sparse, but accents fall on the listed frames. Taiko, shamisen, koto, shakuhachi, hyoshigi clappers, bells, strings-like pads: all synthesised. Rain, broth simmer, wood clacks, steel, splashes, slurp, frog voice: all synthesised.
Silence is an instrument: s17 is silent except for one high bell; the *click* in s18 is dry and alone.
