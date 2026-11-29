---
id: object-centric
title: "Object-centric representation: a primer"
updated: 2026-11-29
---

# Object-centric representation: a primer

## Key ideas

A game screen is a grid of pixels, but a player thinks in things: the ship, each bullet, each
enemy. Object-centric learning tries to make a network see the same way, by splitting a frame into
a set of parts, one vector per object, without anyone labelling the objects. The vectors are
called slots. A model is usually trained to rebuild its input from its slots, so a slot that
covers one whole object is the cheapest way to succeed.

Three ideas recur. First, slots compete: each pixel or patch is shared out among the slots, and
taking away that competition breaks the grouping ([[locatello2020slot#C11]]). Second, what the
model rebuilds decides what it groups: rebuilding raw pixels groups simple synthetic scenes
([[locatello2020slot#C1]]) but fails on realistic ones ([[seitzer2023bridging#C4]],
[[kipf2022conditional#C2]]), while rebuilding motion, depth or the features of a pretrained
network works much better ([[kipf2022conditional#C6]], [[elsayed2022savi#C4]],
[[seitzer2023bridging#C1]]). Third, the number of slots is a choice the scenes don't make for you:
the best count differs by dataset and metric ([[seitzer2023bridging#C9]], [[fan2024adaptive#C3]]).
Quality is usually scored with FG-ARI, how well the slots' masks match the true objects, which is
not the same as being useful to an agent ([[yoon2023investigation#C12]]).

## How the papers relate

### Grid detectors
One family puts a detector in every cell of a coarse grid, each proposing at most one object with
a box. SPAIR's accuracy drops only gently as the object count grows, and it handles more objects
than it saw in training ([[crawford2019spatially#C1]], [[crawford2019spatially#C3]]). SPACE made
it parallel and fast, and works on Atari frames ([[lin2020space#C3]], [[lin2020space#C8]]); it
also shows the family's weak spots: box-size priors that split big objects or miss small ones, and
static objects whose foreground or background label depends on how strong the background model is
([[lin2020space#C10]], [[lin2020space#C9]]). SCALOR and G-SWM extend it to video, tracking dozens
of objects and predicting where they go ([[jiang2020scalor#C2]], [[jiang2020scalor#C5]],
[[lin2020improving#C1]]). A grid caps how many new objects it can find in one frame; the rest are
found only in later frames ([[jiang2020scalor#C3]]).

### Slot Attention and its video successors
Slot Attention drops the grid: a fixed number of slots compete for all the image features over a
few rounds. It matched or beat IODINE on synthetic scenes at a fraction of its memory and training
time ([[locatello2020slot#C1]], [[locatello2020slot#C2]]), and copes with somewhat more objects
than it was trained on when given more slots ([[locatello2020slot#C10]]). SAVi carries slots from
frame to frame. Trained on pixels alone it fails on realistic synthetic video
([[kipf2022conditional#C2]]); predicting optical flow, with a weak hint about where the objects
are in the first frame, it works, and a centre point per object is hint enough
([[kipf2022conditional#C3]], [[kipf2022conditional#C5]], [[kipf2022conditional#C6]]). SAVi++ adds
depth and reaches real driving footage ([[elsayed2022savi#C1]], [[elsayed2022savi#C5]]). Other
work fixes training itself: more stable gradients ([[chang2022object#C4]],
[[chang2022object#C6]]), learned starting slots trained with a straight-through gradient trick; neither works alone
([[jia2023improving#C1]], [[jia2023improving#C5]]), and letting the model drop unneeded slots ([[fan2024adaptive#C1]],
[[fan2024adaptive#C8]]). Related methods learn to segment moving objects from optical flow without
labels ([[yang2021grouping#C1]], [[choudhury2022guess#C1]]); the flow-only one puts every
independently moving object in one layer ([[yang2021grouping#C9]]).

### Slots over frozen features
DINOSAUR runs Slot Attention on top of a frozen self-supervised vision network and rebuilds its
features instead of pixels; it beats pixel-trained slot models by far on synthetic scenes and
gives usable masks on real photos ([[seitzer2023bridging#C1]], [[seitzer2023bridging#C2]]), and
which self-supervised network supplies the features matters little ([[seitzer2023bridging#C5]]).
VideoSAUR brings it to video, learning from how features stay similar over time rather than from
flow ([[zadaianchuk2023videosaur#C3]], [[zadaianchuk2023videosaur#C5]]). SOLV, which rebuilds a
short clip's middle-frame features with slots that can merge, scores 80.8 FG-ARI on MOVi-E against DINOSAUR's
65.1 ([[aydemir2023self#C1]]). Fine-tuning the feature network improves it further, and a model trained
on COCO transfers to unseen datasets ([[didolkar2025transfer#C4]], [[didolkar2025transfer#C11]]).

### Objects for agents
Relational agents attend over a set of entities and generalise to longer puzzles than they were
trained on ([[zambaldi2018relational#C1]], [[zambaldi2018relational#C5]]). In football, attention
over players lets a team of agents start beating a self-play opponent, but hurts a single agent
([[shang2021agentcentric#C1]], [[shang2021agentcentric#C7]]). A controlled study found pretrained
slots as good as true object states on tasks that compare objects ([[yoon2023investigation#C3]]);
on a task where the agent pushes objects, only one slot model (SLATE) came close and the others
failed ([[yoon2023investigation#C2]]); a reach-the-goal task needs no objects
([[yoon2023investigation#C1]]); how the agent pools the slots matters a lot
([[yoon2023investigation#C9]]). ORBiT, a transformer over objects, reaches about human level on 13
Atari games once object positions are given relative to a decision-relevant anchor such as the
player ([[derstroff2026relative#C1]], [[derstroff2026relative#C2]],
[[derstroff2026relative#C15]]).

### Atari objects
OCAtari reads object positions straight from the game's RAM for over forty games, agreeing more
closely with a hand-written colour detector than unsupervised detectors do on 6 of 7 games, and agents trained on them match pixel agents on
several games ([[delfosse2024ocatari#C7]], [[delfosse2024ocatari#C4]],
[[delfosse2024ocatari#C6]]). Using motion as a training signal lifts SPACE's detection on Atari a
long way ([[delfosse2023continuity#C1]]), yet agents fed those detections still fall well short of
agents fed RAM objects ([[delfosse2023continuity#C10]]). HackAtari's game variants show the payoff
and its limit: most object-based agents survive recolouring that breaks pixel agents, but most still
fail when the gameplay changes ([[delfosse2025intelligence#C9]], [[delfosse2025intelligence#C6]],
[[delfosse2025intelligence#C7]]). Relative positions cut that failure under some changes, not all
([[derstroff2026relative#C6]], [[derstroff2026relative#C7]]).

## Open problems

- Where objects come from. Reading objects from RAM has to be written game by game
  ([[delfosse2024ocatari#A2]]); learned detectors agree less with OCAtari's hand-written colour
  detector ([[delfosse2024ocatari#C4]]), and agents fed them do worse ([[delfosse2023continuity#C10]]).
- Small objects and counts. Getting the number of objects right in each frame stays hard, and
  small objects next to large ones get missed ([[delfosse2023continuity#C11]],
  [[aydemir2023self#C11]], [[lin2020space#C10]]).
- Identity over time. Video models can swap or lose objects under occlusion and have no memory for
  objects that leave and return ([[kipf2022conditional#C14]], [[zadaianchuk2023videosaur#C15]]).
- Measuring the right thing. Segmentation scores don't predict how well an agent does
  ([[yoon2023investigation#C12]]).
- What objects buy an agent. Objects help with visual changes, much less with changed rules, and
  the gain depends on choosing a good reference object ([[delfosse2025intelligence#C6]],
  [[derstroff2026relative#C15]]).

## Where our experiments sit

Our target games, vertical shmups, put tens of small sprites on screen at once (30 to 70 in the
X4a plan), many of them bullets: the crowded, small-object case the open problems name.
- `2026-11-27-sprite-grouping` (X3) groups the arcade hardware's sprites into game objects without
  learning, a RAM-style source of objects like OCAtari's for one hardware family. It tests no
  claim.
- `2026-11-28-object-encoder` (X4a) trains slot-based discovery on recorded shmup frames to test
  [[locatello2020slot#C10]], [[seitzer2023bridging#C4]], [[seitzer2023bridging#C9]],
  [[delfosse2023continuity#C2]] and [[cheng2022masked#C12]] at that density. Only a partial run happened and its pilot failed
  the first gate, so every verdict is inconclusive; see its `results.md`.
- `2026-11-24-occam-hackatari-mac-smoke` reran published HackAtari agents on a Mac against
  [[delfosse2025intelligence#C8]], [[delfosse2025intelligence#C9]] and
  [[delfosse2025intelligence#C11]]; as a small smoke run its verdicts are inconclusive.

<!-- kb:written-against
aydemir2023self status=read tldr=bdb1e263 related=2b7e2513 limitations=4bf340d1 experiments=d789759b C1=44ee9e0c C2=994bb547 C3=972b107e C4=cf1ec083 C5=f7ee8713 C6=cbc4660c C7=c01233e0 C8=1c86b62d C9=84c7e506 C10=0ff57a1e C11=4d1c2947 C12=6a74c709 C13=bf50ce64 A1=df42515e A2=7f8c5f6e A3=92b0a169 A4=a81dae6c A5=b22c627c A6=4451d9a2 A7=ecb4669e A8=0ec2236b
chang2022object status=read tldr=19a07ac5 related=4d736b13 limitations=aaaca1aa experiments=d789759b C1=64dec41c C2=fd520663 C3=3cd8ec84 C4=eb6f7996 C5=a3efb235 C6=97586389 C7=6104ea78 C8=ddf2e405 C9=fff46559 C10=d9de330f C11=785bf192 C12=d837592c C13=0aa9be69 A1=915caf2f A2=d5be665b A3=49ab4cb0 A4=34d8f7fb A5=1c9fdff3
cheng2022masked status=read tldr=ad51b2ef related=7ef57209 limitations=de31b1d7 experiments=14ae7bce C1=61699443 C2=a7411fe7 C3=8c9438c5 C4=cae9babc C5=5820dea7 C6=c41227d1 C7=3781b6ea C8=4224d427 C9=137bf02a C10=13663f88 C11=18411754 C12=194f214d C13=cc4762de A1=39c2a9aa A2=8c1905a5 A3=5d741436 A4=e8f18f98
choudhury2022guess status=read tldr=8d63e6cb related=3fa41566 limitations=dc2d2603 experiments=d789759b C1=1c45742f C2=8df049eb C3=7ff70130 C4=b910b46d C5=10d4d2f2 C6=b2800c3e C7=15ca0b47 C8=9e59fd61 C9=c4a7a159 C10=8506152d C11=100e779b A1=d79e04b3 A2=9ac5fdd6 A3=8978ee9c A4=c21e1e31 A5=91b8f6b4
crawford2019spatially status=read tldr=1ccbf753 related=ccad9ecc limitations=1fb0f6bb experiments=d789759b C1=b73ac602 C2=7b26efce C3=f9e144f8 C4=ce41311a C5=060eb973 C6=9dcd4370 C7=7c366b12 C8=bd82e25c A1=bf29ad5c A2=a803bfe4 A3=53e58cf6 A4=69c8d9e6
delfosse2023continuity status=read tldr=9e478ca7 related=3b65f065 limitations=fc4e8be1 experiments=a3538c3a C1=20c5a99c C2=31bd7c1c C3=d4f0e114 C4=7f2109b0 C5=3253b1f4 C6=e754f125 C7=2d57ab6c C8=6890e24f C9=0e173876 C10=fc0ff7a6 C11=97c095b5 C12=1b9bc18f C13=ef8e1165 C14=886f2108 A1=d5f56a58 A2=60f584d5 A3=c8e6c06d A4=7bb55d8f A5=d5e6b9cc A6=04a0f02b A7=bb4f43fb A8=09548228
delfosse2024ocatari status=read tldr=623b8831 related=331495f0 limitations=fb176514 experiments=d789759b C1=b8dab83b C2=c34f6845 C3=2d834da4 C4=77d69c7a C5=eda4e0f1 C6=d483cc92 C7=4e0a95ba C8=06e92ca8 A1=9804dbf9 A2=52023dac A3=cf814410 A4=24ce0a22 A5=e668b7a8 A6=6b8f4060 A7=900cadca
delfosse2025intelligence status=read tldr=067c3753 related=bf545046 limitations=33dc9bd0 experiments=e3c97dca C1=d19c217d C2=95187114 C3=bf37282e C4=4331be9f C5=560225e4 C6=5de0e4ce C7=0b5932ba C8=5c579ff5 C9=e2ac6b8b C10=e4a2f56d C11=5a2966a7 C12=cec1cb22 A1=a14bac0c A2=57530d3c A3=f9b0ec65 A4=27785c48 A5=0eb56d24 A6=21faf87d
derstroff2026relative status=read tldr=248cb07d related=9677006f limitations=ff6dd636 experiments=d789759b C1=ccc23a9e C2=12606224 C3=3416b028 C4=f565011f C5=34f7083e C6=21186217 C7=f7be020c C8=c0045b0c C9=0316632c C10=ec1e5faa C11=16d1dba5 C12=bd6ccd05 C13=0cb720dc C14=83bc2b98 C15=8527e18a C16=06895879 C17=e0861539 A1=356eb185 A2=e297351d A3=0783052e A4=ce1a92d6 A5=f7de1a12 A6=b96271e7 A7=fecef4ec A8=318bc3e4 A9=19205758 A10=1055b107 A11=c8dd1754 A12=54670e2d A13=93c7f01d A14=77e631d5 A15=a105cf23
didolkar2025transfer status=read tldr=50e57651 related=947ebeae limitations=7ad47697 experiments=d789759b C1=41523340 C2=b42a43f1 C3=f00ddb64 C4=690d72f5 C5=217e2ec9 C6=3db229f8 C7=21b56733 C8=7522760e C9=10c3c6da C10=cc59aee5 C11=c86c8831 C12=17ce318f C13=a9602aa2 C14=22bf04ec C15=eb02e9ca C16=0eef2c7f A1=b94804a4 A2=7596f8c2 A3=d5863ec1 A4=a06c455c A5=f907e0f0 A6=12f04e87 A7=234ee501
elsayed2022savi status=read tldr=38e8b963 related=676f62f1 limitations=bc510efc experiments=d789759b C1=09cd9210 C2=48935843 C3=1782a9a6 C4=d7cf41ae C5=06c34093 C6=506e5215 C7=3243c4bf C8=b523aff4 C9=dae96493 C10=31ef2e40 C11=e9741cec C12=1d10d55f A1=b4865ce5 A2=43e19fdb A3=5d66556f A4=73f5fca0 A5=fd06f734 A6=8ec4e3a5 A7=6785070e
fan2024adaptive status=read tldr=dfa64c12 related=69f34ea1 limitations=7b964f37 experiments=d789759b C1=4b3fecee C2=75bf9544 C3=0484876e C4=92909787 C5=83343ffc C6=1158f345 C7=783a4c50 C8=78391e85 C9=f95bb032 C10=47c0e74c C11=1804a500 C12=7c760797 C13=7b961e9f C14=d9bcab6d C15=e4d5b38c A1=d7c8e557 A2=01a77377 A3=6cb0ff78 A4=e6838f88 A5=30632f2b A6=ccd2a6c7
jia2023improving status=read tldr=7ebe9fac related=38ed178b limitations=1756661c experiments=d789759b C1=9854f5f6 C2=1d337ea6 C3=20defb0b C4=3f632298 C5=29e320c6 C6=6747d9bf C7=0308017a C8=f9c115b2 C9=113d4700 C10=9b7c2a2e C11=ef128b74 C12=56cf27b2 C13=8444654a C14=9a539961 C15=d899da80 A1=3571cd0d A2=e708ae8c A3=c0631ddb A4=e15fb68c A5=b8a1f775 A6=b54152b1
jiang2020scalor status=read tldr=444c119b related=2b9a814c limitations=a3956da7 experiments=d789759b C1=1ffabc98 C2=994de117 C3=708a395f C4=9495a628 C5=608cfd6f C6=dd333fc1 C7=4e22de97 C8=bd792997 C9=f6e10532 C10=985ce22a C11=41f62ee7 A1=6911dade A2=f9745d3e A3=050be241 A4=8c1d1697 A5=46abfd24
kipf2022conditional status=read tldr=6106fd77 related=3ffa3519 limitations=467c4c9f experiments=d789759b C1=7ec8eab9 C2=2fb159ce C3=4e118dcd C4=c1229387 C5=ecec6b09 C6=a17c9577 C7=c96822f4 C8=e4df3ca6 C9=90cf992b C10=8db7dd42 C11=c58b5faf C12=586db4fb C13=61e6b6de C14=22201bcb C15=8945df2a A1=3592f045 A2=176d5ec2 A3=63e420a8 A4=1dd80f48 A5=1f0e2e8c A6=6b423677
lin2020improving status=read tldr=f27aab70 related=9e8874c1 limitations=3aacd991 experiments=d789759b C1=8ef68e13 C2=b865a630 C3=4ff9e4ac C4=9b5af08f C5=7024f087 C6=2f14802d C7=6cf7cf55 C8=711e180b C9=102598bb A1=37f99944 A2=d76e69af A3=07dd6b9d A4=6305a799 A5=540b9054
lin2020space status=read tldr=652f9057 related=c90e96fd limitations=035d6341 experiments=d789759b C1=44e85f3a C2=0a898ac2 C3=e0b75004 C4=6596acbb C5=105352af C6=168f4b84 C7=15153dcd C8=8cee1d83 C9=bf407bdb C10=8f1a8d14 A1=3faba4f3 A2=f2ddc630 A3=a9dce51b A4=4625f5bd A5=8bdb6033 A6=6b7e5144 A7=486f723f
locatello2020slot status=read tldr=63778e89 related=6c41d16d limitations=794ecfa8 experiments=77642bea C1=b46697c7 C2=20eb65f6 C3=d6727603 C4=b58242f3 C5=37110248 C6=5e8de418 C7=2fbd1f08 C8=288c9000 C9=9116ce1e C10=61de75a8 C11=1d4164d2 C12=d42923c0 C13=6066c32f A1=7933b20d A2=689c03f7 A3=0033f981 A4=1d290d77 A5=e51245da A6=27ea1ed8
seitzer2023bridging status=read tldr=4aefdcda related=08394660 limitations=dca4e633 experiments=bd1d01fa C1=0dda0ff1 C2=18451761 C3=529a62b0 C4=c4aff6d8 C5=cd298eb0 C6=77dabb3a C7=69e007bd C8=b70c5bad C9=306d1d0d C10=a473d296 C11=d2c423d4 C12=4b031d76 C13=fa5300fa C14=1b2c9f40 C15=babd2252 C16=ba93ffb5 A1=0fc536f9 A2=1e813282 A3=a1b4dbfc A4=03a5d12a A5=ce395d7e
shang2021agentcentric status=read tldr=5986d556 related=a1d5002d limitations=c9b14fe7 experiments=d789759b C1=f3fddecc C2=e3fbf1e3 C3=48329b8e C4=5bf5c6db C5=7d94824f C6=ef7055c1 C7=152ac8ee C8=10e051d9 C9=6af67740 C10=a8f01628 C11=6032338a C12=20bfd9dc C13=d5b0d9cf A1=19a9df5c A2=1da4f76a A3=4fb03268 A4=25004045 A5=56b306fb A6=9927e3f1 A7=e6ee69b8 A8=9544d2d4 A9=1ca15d29 A10=9e0740c8
yang2021grouping status=read tldr=cd178a1c related=ddafcc75 limitations=d64e02e7 experiments=d789759b C1=dc2f9efa C2=c671cde1 C3=41288757 C4=89513dfc C5=73191ebc C6=002f1792 C7=9218b8eb C8=f3608b4d C9=0ce53501 C10=a8133137 A1=33315d33 A2=ab292e74 A3=08c2733b A4=7507803d
yoon2023investigation status=read tldr=23605f9e related=c1022cdc limitations=04072adf experiments=d789759b C1=164523f0 C2=da37366a C3=19b1119a C4=41ec572e C5=5e57dd81 C6=8f4376d1 C7=d9191c73 C8=16076fa3 C9=e61c21d9 C10=dea62406 C11=4c7861d2 C12=97e113ce C13=f54de850 C14=54e2b6f3 A1=58452aa3 A2=952ed6e2 A3=9a256ece A4=aabbcac1 A5=88764092
zadaianchuk2023videosaur status=read tldr=aabeb20a related=a65baf92 limitations=e12d7ef3 experiments=d789759b C1=e73e52e3 C2=745b438c C3=e8ae5988 C4=a43bc2bd C5=8895125c C6=72e9b0ac C7=b0b5ce4c C8=92f59092 C9=ed8e144c C10=f68fa543 C11=f8d6ba88 C12=81283162 C13=2660ee3e C14=ed0991aa C15=8df0f90d C16=48ef2da3 C17=f0ac1b31 C18=8f99a8b0 C19=2ac4d7dd C20=a012664c C21=ca04e08c A1=8aa215b9 A2=2ea0821f A3=13eab37a A4=27039758 A5=a65a59dd A6=9bf3b6fd
zambaldi2018relational status=read tldr=34ce2fab related=3ba00594 limitations=cdc9e1d2 experiments=d789759b C1=65769616 C2=ba3b29d8 C3=5f2a3425 C4=0934d2e2 C5=e4b0b847 C6=e5c775e2 C7=4670ed42 C8=35a07625 C9=515eecc1 C10=02a44d9b C11=bf22ca30 A1=86142552 A2=0414f704 A3=8f46252b A4=718f727f A5=bc2c9887 A6=a6bfcda5
2026-11-24-occam-hackatari-mac-smoke status=done plan=550e7e2a results=38df3b07
2026-11-27-sprite-grouping status=done plan=f6ee255b results=931a70b6
2026-11-28-object-encoder status=done plan=b57b377a results=a923e940
-->
