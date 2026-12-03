# Failure cases: what to look at and how to talk about them

Where the cases come from: `results/failures/failure_cases.csv` (the selected photos and their scores) and the figures `results/figures/failures_vangogh.png` and `failures_ukiyoe.png`. Selection rule, fixed before any result: for each method and style, the four test photos with the lowest content score C1, the highest fine-detail energy H2, and the lowest painting probability S2. For SDEdit the setting is strength 0.6.

How to read a figure: each row is one criterion, each pair of pictures is photo then output. Rows 1 to 3 are the GAN, rows 4 to 6 are SDEdit.

## Groups I see (all causes are hypotheses; no experiment here isolates them)

| Method | Group | What you see | Hypothesis |
|---|---|---|---|
| GAN | Empty or hazy regions (lowest C1) | Fog, calm water and bare sky get an invented colour: a yellow-green cast for Van Gogh, a beige wash with vertical strokes for Ukiyo-e | With no edges to follow, the generator fills the area with the style's typical colour |
| GAN | Dense detail (highest H2) | Forest floors, rock piles, waterfalls turn into noisy, over-textured patches | Painted textures in the training set are strong, so fine texture is amplified |
| GAN | Dark or framed photos (lowest S2) | Star trails, night skies and photos with a black border stay photographic; the border becomes a visible frame | Few dark examples in the training paintings |
| SDEdit | Content rewritten (lowest C1) | Rock piles become figures, a waterfall becomes a decorative pattern, mountains become Fuji-like peaks | Once enough noise erases the photo's structure, the prompt pulls the model to typical scenes of the style |
| SDEdit | Over-dense strokes (highest H2) | Foliage and rocks become busy strokes | The model paints texture where the photo had texture |
| SDEdit | Barely changed (lowest S2) | Bright blue skies, blue-hour city lights, saturated sunsets stay photographic at strength 0.6 | Strong colour and light structure survive that much noise |

## How to answer "why does it fail?"
1. Say what you see (the table, column 3).
2. Say it is a hypothesis, and what experiment would test it (for example, run the GAN on hazy photos with a contrast boost; run SDEdit on the same photos at higher strength).
3. Do not claim a cause you did not isolate.

## A trap to avoid
The failure cases are chosen by the same metrics that score the methods, so they show where each metric flags a photo. They are not a random sample of mistakes. The qualitative figure (`qualitative_*.png`) uses the first six photos of the fixed test list, which is the fair picture of typical behaviour.
