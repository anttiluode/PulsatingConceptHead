"""Riddles with known one-word answers: the 36 from Next's Riddle Garden plus 64 more.

No riddle contains any answer word, so Qwen has to think the answer, not copy it.
"""

RIDDLES = {
    # from Next (Riddle Garden)
    "apple": ["Find something sweet and crunchy that grows on a tree.", "Go to the round red fruit."],
    "key": ["Find the thing that opens a lock.", "Go to the small metal thing on a keyring that unlocks things."],
    "bread": ["Find something a baker makes from flour.", "Go to the food you slice to make a sandwich."],
    "knife": ["Find the tool with a sharp blade for cutting.", "Go to what a cook uses to chop vegetables."],
    "cup": ["Find something you drink tea from.", "Go to the small container with a handle for hot drinks."],
    "shoe": ["Find something you wear on your foot.", "Go to what you tie with laces before a walk."],
    "rope": ["Find something long you can tie knots in.", "Go to what sailors use to tie a vessel to the dock."],
    "fish": ["Find the animal that swims with fins and gills.", "Go to what an angler hopes to catch."],
    "bone": ["Find what a puppy loves to chew.", "Go to the hard white part of a skeleton."],
    "coin": ["Find a small round piece of metal money.", "Go to what you drop into a piggy bank."],
    "flower": ["Find something with petals that smells nice.", "Go to what a honeybee visits for nectar."],
    "book": ["Find something with pages you can read.", "Go to what you borrow from a library."],
    "lamp": ["Find what you switch on to light a dark room.", "Go to the thing with a bulb and a shade."],
    "hammer": ["Find the tool for hitting nails.", "Go to what a carpenter swings to drive in a nail."],
    "ball": ["Find a round toy you can throw and kick.", "Go to what players chase across a soccer field."],
    "hat": ["Find something you wear on your head.", "Go to what a magician pulls a bunny out of."],
    "clock": ["Find what tells you the time.", "Go to the thing with hands that ticks on the wall."],
    "spoon": ["Find what you eat soup with.", "Go to what you stir sugar into tea with."],
    # new
    "dog": ["Find the pet that barks and wags its tail.", "Go to the animal people walk on a leash."],
    "cat": ["Find the furry pet that purrs and chases mice.", "Go to the pet that meows."],
    "cow": ["Find the farm animal that gives us milk.", "Go to the animal that says moo."],
    "horse": ["Find the animal people ride and put a saddle on.", "Go to the animal that pulls a carriage and neighs."],
    "owl": ["Find the bird that hoots at night.", "Go to the wise night bird with big round eyes."],
    "bee": ["Find the buzzing insect that makes honey.", "Go to the striped insect that can sting you."],
    "snake": ["Find the long animal with no legs that slithers.", "Go to the reptile that hisses and sheds its skin."],
    "frog": ["Find the green animal that hops and croaks.", "Go to what a tadpole grows into."],
    "rabbit": ["Find the animal with long ears that hops and eats carrots.", "Go to the furry animal that lives in a burrow and twitches its nose."],
    "lion": ["Find the animal with a mane, king of the jungle.", "Go to the animal that roars on the African savanna."],
    "sun": ["Find what shines in the sky during the day.", "Go to the star that gives Earth light and warmth."],
    "moon": ["Find what shines in the night sky and has phases.", "Go to what astronauts walked on in 1969."],
    "rain": ["Find the water that falls from clouds.", "Go to the weather that leaves puddles on the street."],
    "snow": ["Find the cold white flakes that fall in winter.", "Go to the white powder that covers the ground after a blizzard."],
    "river": ["Find the long stream of water that flows to the sea.", "Go to the flowing water with banks on each side."],
    "mountain": ["Find the very tall natural peak that climbers climb.", "Go to the high land with a summit, taller than a hill."],
    "bridge": ["Find what lets a road cross over water.", "Go to the structure that spans a canyon."],
    "train": ["Find the vehicle that runs on rails.", "Go to what stops at a station and blows a whistle."],
    "boat": ["Find the small vessel that floats on a lake.", "Go to what you row with oars."],
    "plane": ["Find the machine with wings that flies passengers.", "Go to what takes off from a runway at the airport."],
    "doctor": ["Find the person who treats sick patients.", "Go to the person with a stethoscope in a hospital."],
    "teacher": ["Find the person who gives lessons in a classroom.", "Go to the person who grades homework at school."],
    "farmer": ["Find the person who grows crops and raises animals.", "Go to the person who drives a tractor in the fields."],
    "piano": ["Find the instrument with black and white keys.", "Go to the large instrument a pianist plays."],
    "drum": ["Find the instrument you hit with sticks.", "Go to what keeps the beat in a marching band."],
    "bed": ["Find what you sleep in at night.", "Go to the furniture with a mattress and pillows."],
    "door": ["Find what you open to walk into a room.", "Go to the thing with a handle and hinges that you knock on."],
    "window": ["Find the glass in a wall that you look out of.", "Go to what you open to let fresh air into a room."],
    "pencil": ["Find what you write with that has an eraser on the end.", "Go to the wooden writing tool you sharpen."],
    "candle": ["Find the wax stick with a wick that you light.", "Go to what you blow out on a birthday cake."],
    "mirror": ["Find the glass that shows your reflection.", "Go to what you look into to comb your hair."],
    "umbrella": ["Find what you open over your head when it pours.", "Go to what keeps you dry in a storm."],
}


def riddle_list():
    return [(w, r) for w, rs in RIDDLES.items() for r in rs]
