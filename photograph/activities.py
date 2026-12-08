"""Zero-shot activity tagging from CLIP image embeddings (local). A photo gets an activity only if its softmax probability over
(activities + null prompts) is >= THRESH. Only activities in APPROVED are ever written to the graph: each was judged by a human
on fresh random samples of the author's private library; football, ice skating and ice hockey failed that bar and are excluded."""
import functools, numpy as np
from . import core

METHOD = "clip-zero-shot-v4"
THRESH = 0.5
LOGIT_SCALE = 100.0   # CLIP's learned scale
APPROVED = ["baseball", "basketball", "cooking", "birthday party", "skiing", "dancing", "sledding", "handball",
            "sailing", "climbing", "sightseeing", "wedding", "concert"]

ACT = {  # activity -> prompt templates (averaged)
 "hiking": ["people hiking on a mountain trail", "a hiker walking in nature"], "cycling": ["people cycling on bicycles", "riding a bike"],
 "swimming": ["people swimming in water", "swimming in a pool or the sea"], "skiing": ["people skiing on a snowy slope", "a skier on a ski slope"],
 "snowboarding": ["a snowboarder on a snowy slope"], "running": ["a person running outdoors", "runners in a race"],
 "climbing": ["a person rock climbing", "climbing a wall"], "camping": ["a tent camping outdoors", "people at a campsite"],
 "fishing": ["a person fishing", "fishing with a rod by the water"], "sailing": ["a sailing boat on the sea", "people sailing"],
 "surfing": ["a person surfing a wave", "a surfer on a board"], "kayaking": ["people kayaking or canoeing on water", "paddling a kayak"],
 "skateboarding": ["a person skateboarding"], "dancing": ["people dancing", "a dance performance"],
 "concert": ["a live music concert on stage", "a crowd at a concert"], "wedding": ["a wedding ceremony with a bride and groom", "wedding party"],
 "birthday party": ["a birthday party with a cake and candles", "children at a birthday party"], "party": ["people at a party celebrating", "friends partying with drinks"],
 "cooking": ["a person cooking in a kitchen", "preparing food in a kitchen"], "dining": ["people dining at a restaurant table", "people eating a meal together"],
 "barbecue": ["a barbecue grill with meat", "people grilling outdoors"], "picnic": ["a picnic on the grass", "a picnic blanket with food"],
 "shopping": ["people shopping in a store or market", "a shopping street"], "sightseeing": ["tourists sightseeing in a city", "tourists in front of a famous landmark"],
 "playing with children": ["a child playing", "children playing at a playground"], "reading": ["a person reading a book"],
 "gardening": ["a person gardening", "working in a garden"], "painting": ["a person painting a picture", "an artist painting"],
 "football": ["people playing soccer", "a soccer match on a green pitch", "a european football stadium"],
 "baseball": ["a baseball game", "a baseball player with a bat", "a baseball stadium", "a baseball game seen from the stands with a crowd",
              "baseball practice in an indoor sports hall", "people wearing baseball uniforms", "a baseball field with players", "a major league baseball game at a big ballpark"], "basketball": ["a basketball game", "a player shooting a basketball"],
 "ice skating": ["people ice skating on an ice rink", "an ice skater"],
 "ice hockey": ["an ice hockey game", "hockey players on an ice rink"], "handball": ["a handball game in a sports hall", "players throwing a handball"],
 "sledding": ["children sledding down a snowy hill", "a sled on snow"], "tennis": ["a person playing tennis", "a tennis court"],
 "golf": ["a person playing golf", "a golf course"], "playing music": ["a person playing a guitar or piano", "a musician playing an instrument"],
 "fireworks": ["fireworks in the night sky"], "christmas": ["a christmas tree with decorations", "christmas celebration"],
 "driving": ["a person driving a car", "a road trip in a car"], "traveling": ["people at an airport or train station", "a person traveling with luggage"],
}
NULL = ["a landscape photo", "a photo of a building", "a portrait of a person", "a selfie", "a photo of a street", "a photo of a room interior",
        "a photo of an animal", "a close up photo of an object", "a photo of a plate of food", "a screenshot or a document", "a photo of a car",
        "a photo of the sky", "a photo of a plant or flower", "a group photo of people posing", "a blurry photo",
        "people walking in the snow", "a person walking on a winter path", "a kitchen under renovation", "assembling furniture in a room",
        "a child eating", "a close up of a hand", "a sports match on tv", "a handball or volleyball game",
        "the interior of a mosque or church", "a stage performance by children", "a crowd in a sports arena", "a group of people standing together",
        "a tram or streetcar on a city street", "a public transport vehicle on a road", "a statue or a monument"]

NAMES = list(ACT)


@functools.lru_cache(1)
def _targets():
    import torch
    A = torch.stack([torch.nn.functional.normalize(core.embed_many(ACT[n]).mean(0), dim=-1) for n in NAMES])
    return torch.cat([A, core.embed_many(NULL)])


def tag(emb: np.ndarray) -> list[tuple[str | None, float]]:
    """(activity or None, probability) per image embedding row; activities outside APPROVED are dropped."""
    import torch
    P = torch.softmax(LOGIT_SCALE * (torch.tensor(emb, dtype=torch.float32) @ _targets().T), dim=1).numpy()
    best = P[:, :len(NAMES)].argmax(1); prob = P[np.arange(len(P)), best]
    return [(NAMES[i] if p >= THRESH and NAMES[i] in APPROVED else None, float(p)) for i, p in zip(best, prob)]
