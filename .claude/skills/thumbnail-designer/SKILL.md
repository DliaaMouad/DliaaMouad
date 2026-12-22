---
name: thumbnail-designer
description: Design YouTube thumbnails in the house style (one big lit face, neutral background, one accent colour, four words or fewer, something hidden). Use when the user asks for a thumbnail, video cover, or a new version of one.
---

# Thumbnail designer

Input: the video topic or title, plus a photo of the user. Output: a 1920x1080 JPG.
Ask only for what is missing. Without a photo, use the placeholder and say so.

## 1. Pick the idea first

Every thumbnail withholds one thing the viewer wants. Pick the template by what is withheld:

| Template | Use for | What is hidden |
|---|---|---|
| `reveal.html` | mistakes, lists, "why you..." | answers under blue tape, one half peeled |
| `journey.html` | roadmaps, courses, zero-to-X | some steps on the curve are pixelated |
| `number.html` | challenges, long videos, results | the sentence stops at "..." |

Offer 2-3 one-line concepts when the user gives only a topic, then build the one they pick.
Numbers and results must be true for the video. Ask; never invent a figure.

## 2. Rules measured from the reference thumbnails

- **Face:** one person, eyes to camera. Head including cap is 55-70% of frame height, centred at about 50% of the width. Head overlaps the title or number slightly for depth, never enough to hurt reading.
- **Clothes:** plain dark top (navy or black), no pattern. A dark cap frames the face. The skin is the warmest, brightest thing after the text.
- **Light, reveal:** soft key from camera-left, bright cheek about 1.4x the dark cheek, shadow side still open, background near black. Class `key-left lift`.
- **Light, journey:** flat front light, crisp detail, white rim glow against the white grid. Class `key-front rim`.
- **Light, number:** the calmest and most even, no glow, background light at the top and dark at the bottom. Class `key-front`.
- **Expression:** reveal = concerned, mid-sentence. Journey = big smile. Number = small knowing smile.
- **Colour:** neutral background plus ONE accent area. Red and green only as small signals (red = start or problem, green = goal).

| | Background | Text | Accent |
|---|---|---|---|
| reveal | `#070808` to `#4a4a4b` | white, `#131313` on yellow | `#f9f740` title box, `#528edd` tape |
| journey | `#fcfcfb`, grid `#cfcfcf` | `#0b0f14` on blue, white | `#0995f0` bar, `#da1316`, `#0d6b1c` |
| number | `#e5dccc` to `#453d3b` | `#02191f` only | none, the number is the accent |

- **Type:** headline of four words or fewer. Reveal: Inter 600 with the key word in Playfair italic. Journey: Montserrat 800-900. Number: Poppins 800. Handwriting only on the notepad and the curve.
- **Keep clear:** bottom-right 200x80 px (of 1280x720), where YouTube puts the video length.

## 3. Build

Work in a scratch folder, not in the repo: the repo is public, so never commit the user's photos.

```bash
WORK=<scratch path that does not exist yet>
cp -r .claude/skills/thumbnail-designer/templates "$WORK"
python3 -m venv "$WORK/v" && "$WORK/v/bin/pip" install -q "rembg[cpu]"
"$WORK/v/bin/python" -c "
import sys; from PIL import Image, ImageOps; from rembg import remove, new_session
im = remove(ImageOps.exif_transpose(Image.open(sys.argv[1])).convert('RGB'), session=new_session('isnet-general-use'))
im.crop(im.getbbox()).save(sys.argv[2])" photo.jpg "$WORK/face.png"
node .claude/skills/thumbnail-designer/render.js "$WORK/reveal.html" "$WORK/out.jpg"
```

Edit the copied HTML for the words. Set `left`, `top` and `width` on `.face` for every new photo: photos are cropped differently from the placeholder. The cutout must run off the bottom of the frame, and shoulders must not cover the labels (move the labels if they do).

If the photo is already strongly lit from one side, match `key-left` to it (flip the gradient) or drop the class. **Lighting only on the face** (the user asked for this): multiply the whole photo by one smooth brightness map, same factor for R, G and B, about 2x on the cheeks and at most 3.5x under the cap. No eye, glasses, skin-colour, smoothing, sharpening or lens edits. Drop the `key-*` class and the `.face img` filter when the photo is lit this way. Flip mirrored selfies so logos read correctly. Only use photos the user has the right to use, not another creator's face.

## 4. Check before sending

Look at both files `render.js` writes.
- Full size: head size, clean hair edges, nothing covering a word, bottom-right clear.
- `-small.jpg` (168 px): headline and expression still read. If not, cut words or enlarge; do not add effects.
