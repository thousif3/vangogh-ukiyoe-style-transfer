# explain_like_im_8.md: the whole project for an 8-year-old

This is the same story as `study/final_walkthrough.md`, with short sentences and everyday comparisons. The numbers are the real ones from the result files.

## What we wanted to find out

Imagine you have a photo of a mountain lake. Can a computer turn it into a painting, like one by Vincent van Gogh? We tried two ways. Then we asked: which way is better?

We picked two painting styles. One is Van Gogh, with thick swirly brush strokes. The other is a Japanese woodblock print, with flat colours and clear outlines.

## Way number one: the forger and the detective

Think of a game with two players.

The first player is a **forger**. The forger tries to paint fake paintings. The second player is a **detective**. The detective looks at a painting and says "real" or "fake".

At first the forger is bad and the detective catches every fake. But the forger keeps trying, and the detective keeps learning. After a very long time the forger gets so good that it is hard to tell.

There is one more rule. The painting must still show the same lake and the same mountain. So we ask the computer to paint the photo, then turn the painting back into a photo. The new photo must look like the first one. If the mountain disappeared on the way, that is a mistake. This rule is called the **round trip**.

Teaching the forger took about 6 hours for each style. After that it is very fast. It paints one picture in about 0.024 seconds. That is faster than a blink.

## Way number two: sand on a drawing

Think of a photo covered with sand. If you spill a little sand, you can still see the picture. If you spill a lot, you can only see a few colours.

Now imagine a famous artist who has looked at billions of pictures. We say to the artist: "Brush the sand away, and paint it like Van Gogh."

- With **a little sand**, the artist cleans a bit. You still see your photo, just painted a little.
- With **a lot of sand**, the artist has to guess a lot. The artist paints a new picture, and sometimes the mountain turns into a different mountain.

The amount of sand is called the **strength**. We tried six amounts. This artist needs no practice time, but each picture takes about 7.7 seconds.

## How we decided which one is better

We looked at three things, like a teacher who grades a drawing.

1. **Does it look like a painting of that kind?** (style)
2. **Is it still the same place?** (content)
3. **Does it look like one nice picture, without weird bits?** (coherence)

A computer cannot "feel" a painting, so we used measuring tools. One tool asks: "Do the colours and strokes feel like a real Van Gogh?" Another asks: "Is the mountain still in the same spot?"

We made a rule before we saw any result. It said: "Compare the two ways only when they keep the same amount of the photo." This is fair, like a race where everyone starts on the same line. We wrote the rule down first so nobody could change it to make a favourite win.

## What we found

- When both ways kept the same amount of the photo, the forger's pictures looked more like real paintings, by our measuring tools. This was true for both painting styles.
- The sand artist, with a lot of sand, changes the picture much more. To the eye, it can look more like a Van Gogh, but the mountains and trees are not the same any more.
- So our tools say one thing and our eyes say another. We did not pick a winner. We also did not ask other people to judge, so we cannot say what they would choose.

## Where things went wrong

- Foggy photos: the forger painted a yellow-green colour where there was nothing to paint.
- Photos with lots of tiny things, like leaves: the forger made noisy patches.
- Dark photos with a black frame: the forger left the frame, and it stayed a photo.
- The sand artist sometimes turned rocks into little people.
- Bright blue skies and sunsets hardly changed with only a little sand.

We say these are our guesses about why. We did not test them.

## How it was built

A computer helper (an AI) wrote the code, ran the experiments and wrote the first drafts, while a person told it what to do, watched the runs, and checked the results.

## Three-line recap

1. We tried two ways to turn photos into paintings: a forger that practised for hours, and an artist who cleans sand off a photo.
2. When both kept the same amount of the photo, the forger's pictures looked more like real paintings by our tools, but the artist with lots of sand looks more painterly to the eye.
3. We did not pick a winner, and we told everyone what we did not test.
