#!/usr/bin/env python3
"""
solitude.py - karli gece sahnesi (piksel art), Python ile.

Kurulum :  pip install numpy pillow opencv-python
Calistir:  python solitude.py                    # pencerede oynat (q veya ESC = cik)
           python solitude.py --save sahne.mp4   # videoya kaydet (.gif de olur)
Secenekler: --seconds 10  --fps 30  --scale 6  --flakes 420  --hud
"""
import argparse
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

W, H = 128, 146                      # piksel-art cozunurlugu
HORIZON = int(H * 0.50)
SNOW = np.array([210, 228, 245], np.float32)
WARM = np.array([255, 150, 55], np.float32)


def fx(v): return int(round(v * (W - 1)))
def fy(v): return int(round(v * (H - 1)))


def smooth_noise(gh, gw, seed):
    """Dusuk cozunurluklu rastgele alani pürüzsüzce HxW'ye buyutur (0..1)."""
    r = (np.random.default_rng(seed).random((gh, gw)) * 255).astype(np.uint8)
    return np.asarray(Image.fromarray(r).resize((W, H), Image.BICUBIC), np.float32) / 255


def gauss_layer(cx, cy, rx, ry, color, strength):
    """Elips seklinde yumusak isik (H, W, 3)."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    g = np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2))
    return g[..., None] * np.asarray(color, np.float32) * strength


class Scene:
    def __init__(self, n_flakes=420):
        self.rng = np.random.default_rng(11)
        self.windows = []                       # (x0, y0, x1, y1, periyot, faz, acik_orani)
        self.lights = []                        # (katman, faz, titreme_siddeti)
        self._build_base()
        self._build_lights()
        self._build_snow(n_flakes)

    # ------------------------------------------------------------ sabit zemin
    def _sky(self):
        t = np.clip(np.linspace(0, 1, H, dtype=np.float32) / (HORIZON / H), 0, 1)[:, None, None]
        top, mid, low = (np.array(c, np.float32) for c in ([16, 46, 62], [26, 48, 92], [52, 78, 124]))
        a = top + (mid - top) * np.clip(t / .6, 0, 1)
        b = mid + (low - mid) * np.clip((t - .6) / .4, 0, 1)
        sky = np.repeat(np.where(t < .6, a, b), W, axis=1)
        return sky * (0.82 + 0.32 * smooth_noise(6, 8, 1)[..., None])

    def _ground(self):
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d = np.clip((yy - HORIZON) / (H - HORIZON), 0, 1)
        warp = np.sin(yy * .09 + xx * .03) * 3
        h = (np.sin((xx + warp) * .07 + yy * .11) + .7 * np.sin(xx * .13 - yy * .07 + 1.3)
             + .5 * np.sin(xx * .045 + yy * .2 + 2.1)) / 2.2 + .6 * smooth_noise(9, 10, 3)
        gx, gy = np.gradient(h)
        light = np.floor(np.clip(.5 - gy * 2.4 - gx * .8, 0, 1) * 6) / 6          # posterize
        sh, md, hi = (np.array(c, np.float32) for c in ([22, 42, 84], [52, 94, 140], [150, 192, 222]))
        col = sh + (md - sh) * np.clip(light * 2, 0, 1)[..., None]
        col = col + (hi - col) * np.clip(light * 2 - 1, 0, 1)[..., None]
        far = np.array([66, 96, 142], np.float32)
        k = np.clip(d * 1.7 + .15, 0, 1)[..., None]
        return far + (col - far) * k

    def _build_base(self):
        base = self._sky()
        base[HORIZON:] = self._ground()[HORIZON:]
        im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(im)

        # binalar
        for x0, y0, x1, col in [(0, .17, .32, (14, 24, 48)), (.32, .29, .47, (18, 30, 56)),
                                (.88, .18, 1.0, (16, 26, 50)), (.83, .31, .89, (20, 32, 58))]:
            d.rectangle([fx(x0), fy(y0), fx(x1), HORIZON + 3], fill=col)
            d.line([fx(x0), fy(y0), fx(x1), fy(y0)], fill=(70, 100, 140))      # catida kar
        # pencereler
        for (x0, x1, y0, y1) in [(0, .30, .22, .47), (.33, .45, .33, .47), (.89, .99, .23, .50)]:
            for gy in np.arange(y0, y1, .065):
                for gx in np.arange(x0 + .02, x1 - .03, .055):
                    rect = (fx(gx), fy(gy), fx(gx) + 2, fy(gy) + 3)
                    if .23 < gx < .51 and .35 < gy < .62:          # durak camini kapatma
                        continue
                    on = self.rng.random() < .55
                    d.rectangle(rect, fill=(14, 22, 42))
                    if on:
                        self.windows.append((*rect, self.rng.uniform(5, 14), self.rng.random(),
                                             self.rng.uniform(.82, 1.0)))
        # sol ust govde + ciplak dallar
        d.polygon([(0, 0), (fx(.045), 0), (fx(.035), fy(.22)), (0, fy(.24))], fill=(10, 16, 26))
        for (a, b, c, e) in [(.04, .03, .16, .06), (.15, .05, .21, .02), (.35, 0, .38, .09), (.38, .09, .35, .15),
                             (.38, .09, .42, .13), (.55, 0, .58, .05), (.58, .05, .55, .13), (.58, .05, .63, .08),
                             (.82, 0, .78, .06), (.78, .06, .80, .1)]:
            d.line([fx(a), fy(b), fx(c), fy(e)], fill=(8, 14, 24))
        # uzaktaki cam agaclari
        for tx in (.02, .08, .13):
            for k in range(4):
                y = fy(.38 + k * .035)
                d.polygon([(fx(tx), y - 6), (fx(tx) - 5 - k, y + 3), (fx(tx) + 5 + k, y + 3)], fill=(12, 26, 38))

        # otobus duragi
        x0, x1, y0, y1 = fx(.245), fx(.49), fy(.395), fy(.605)
        d.rectangle([x0, y0, x1, y1], fill=(36, 64, 96))                              # cam
        d.rectangle([x0 + 8, fy(.52), x0 + 22, fy(.55)], fill=(112, 72, 50))          # bank
        d.rectangle([x0 + 8, fy(.55), x0 + 9, y1], fill=(60, 40, 30))
        d.rectangle([x0 + 21, fy(.55), x0 + 22, y1], fill=(60, 40, 30))
        d.rectangle([x0 - 1, y0 - 3, x1 + 1, y0], fill=(26, 30, 44))                  # cati
        d.line([x0 - 2, y0 - 4, x1 + 2, y0 - 4], fill=(196, 218, 236), width=1)       # catida kar
        for px in (x0 - 1, (x0 + x1) // 2 + 3, x1):
            d.rectangle([px, y0, px + 1, y1 + 1], fill=(20, 24, 36))                  # direkler
        d.rectangle([x1 + 2, fy(.55), x1 + 5, y1], fill=(16, 20, 30))                 # cop kutusu
        d.rectangle([fx(.42), fy(.445), fx(.435), fy(.46)], fill=(255, 190, 100))     # ic lamba

        # ayak izleri
        for i in range(26):
            t = i / 25
            px = fx(.30 + .20 * t + .02 * np.sin(t * 9)) + (1 if i % 2 else -1)
            py = fy(.97 - .34 * t)
            d.ellipse([px, py, px + 2, py + 1], fill=(30, 56, 96))

        # sokak lambalari
        for lx, top, bot, w2 in [(.78, .24, .62, 2), (.57, .35, .55, 1), (.66, .405, .515, 1)]:
            x, yt, yb = fx(lx), fy(top), fy(bot)
            d.rectangle([x, yt + 6, x + w2 - 1, yb], fill=(10, 14, 24))
            d.rectangle([x - 1 - w2 // 2 * 0, yb - 3, x + w2, yb], fill=(12, 16, 26))
            d.rectangle([x - 1 - (w2 - 1), yt, x + w2, yt + 5 + (w2 - 1)], fill=(255, 205, 95))
            d.polygon([(x - 2 - w2, yt), (x + w2 + 1, yt), (x, yt - 3 - w2)], fill=(24, 26, 34))

        # korkuluk
        for (ya, yb_) in [(.70, .85), (.755, .90)]:
            d.line([fx(.765), fy(ya), fx(1.0), fy(yb_)], fill=(10, 16, 28), width=1)
        d.line([fx(.765), fy(.695), fx(1.0), fy(.845)], fill=(170, 205, 230))         # ustte kar
        for t in np.linspace(0, 1, 6):
            px, py = fx(.77 + .23 * t), fy(.70 + .15 * t)
            d.line([px, py, px, py + 11], fill=(10, 16, 28))

        self.base = []
        for flick in (0, 1):                                                         # kedi kuyrugu iki hal
            im2 = im.copy()
            self._cat(ImageDraw.Draw(im2), fx(.72), fy(.608), flick)
            self.base.append(np.asarray(im2, np.float32))

        # pencere indeks haritasi
        self.win_idx = np.full((H, W), len(self.windows), np.int32)
        for i, w in enumerate(self.windows):
            self.win_idx[w[1]:w[3] + 1, w[0]:w[2] + 1] = i

    @staticmethod
    def _cat(d, cx, by, flick):
        c = (6, 8, 14)
        d.ellipse([cx - 4, by - 10, cx + 4, by], fill=c)
        d.ellipse([cx - 3, by - 15, cx + 3, by - 9], fill=c)
        d.polygon([(cx - 3, by - 13), (cx - 3, by - 18), (cx - 1, by - 15)], fill=c)
        d.polygon([(cx + 3, by - 13), (cx + 3, by - 18), (cx + 1, by - 15)], fill=c)
        pts = [(cx + 4, by - 1), (cx + 8, by - 2), (cx + 9, by - 6)] if not flick else \
              [(cx + 4, by - 1), (cx + 9, by - 1), (cx + 11, by - 4)]
        d.line(pts, fill=c, width=1)

    # ------------------------------------------------------------ isiklar
    def _build_lights(self):
        halo = lambda x, y, r, s: gauss_layer(fx(x), fy(y), r, r * .9, WARM, s)
        pool = lambda x, y, rx, ry, s: gauss_layer(fx(x), fy(y), rx, ry, (235, 135, 55), s)
        core = lambda x, y, s: gauss_layer(fx(x), fy(y), 2.2, 3, (255, 210, 100), s)
        L = lambda layer, faz, amp: self.lights.append((layer, faz, amp))
        L(halo(.78, .27, 15, .55) + core(.78, .27, .8) + pool(.74, .625, 26, 4.2, 1.35), 0.0, .06)   # ana lamba
        L(halo(.57, .365, 8, .50) + core(.57, .365, .6) + pool(.55, .55, 12, 2.6, .8), 1.7, .08)  # orta lamba
        L(halo(.66, .42, 5, .45) + core(.66, .42, .5) + pool(.66, .515, 6, 1.2, .35), 3.1, .10)    # uzak lamba
        L(halo(.43, .45, 6, .35) + pool(.40, .60, 19, 4.6, 1.1), 4.4, .05)                           # durak ici

    # ------------------------------------------------------------ kar
    def _build_snow(self, n):
        r = self.rng
        self.n = n
        self.x = r.random(n) * W
        self.y = r.random(n) * H
        layer = r.random(n)
        self.size = np.where(layer > .9, 2, 1)
        self.vy = np.where(layer > .9, r.uniform(22, 32, n), np.where(layer > .3, r.uniform(14, 22, n), r.uniform(8, 14, n)))
        self.alpha = np.where(layer > .9, .95, np.where(layer > .3, .8, .45)).astype(np.float32)
        self.phase = r.random(n) * 6.28

    def _snow_step(self, t, dt):
        gust = 3 + 4 * np.sin(t * .35) + 2 * np.sin(t * 1.1)
        self.y += self.vy * dt
        self.x += (gust * (self.vy / 20) + np.sin(t * 1.3 + self.phase) * 4) * dt
        out = self.y >= H
        self.y[out] = -2
        self.x[out] = self.rng.random(out.sum()) * W
        self.x %= W

    # ------------------------------------------------------------ kare
    def render(self, t, dt, scale=6, hud=False):
        flick = int((t % 3.0) < .45)
        img = self.base[flick].copy()

        # yanip sonen pencereler
        state = np.zeros(len(self.windows) + 1, np.float32)
        for i, (_, _, _, _, per, ph, on) in enumerate(self.windows):
            state[i] = 1.0 if ((t / per + ph) % 1.0) < on else 0.0
        img += state[self.win_idx][..., None] * np.array([255, 175, 75], np.float32) * .95

        # lamba isiklari (hafif titreme)
        for layer, ph, amp in self.lights:
            f = 1 - amp + amp * (np.sin(t * 7.3 + ph * 5) * .5 + .5) + .03 * np.sin(t * 19 + ph)
            img += layer * f

        # kar
        self._snow_step(t, dt)
        xi, yi = self.x.astype(int) % W, np.clip(self.y.astype(int), 0, H - 1)
        for dx, dy in [(0, 0), (1, 0), (0, 1), (1, 1)]:
            m = (self.size == 2) if (dx or dy) else np.ones(self.n, bool)
            xs, ys = (xi[m] + dx) % W, np.clip(yi[m] + dy, 0, H - 1)
            a = self.alpha[m][:, None]
            img[ys, xs] = img[ys, xs] * (1 - a) + SNOW * a

        # vinyet
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r2 = ((xx - W / 2) / (W * .75)) ** 2 + ((yy - H / 2) / (H * .75)) ** 2
        img *= (1 - .35 * r2)[..., None]

        out = np.clip(img, 0, 255).astype(np.uint8)
        out = cv2.resize(out, (W * scale, H * scale), interpolation=cv2.INTER_NEAREST)
        if hud:
            bar = out.copy()
            cv2.rectangle(bar, (0, out.shape[0] - 22), (out.shape[1], out.shape[0]), (8, 12, 18), -1)
            out = cv2.addWeighted(bar, .75, out, .25, 0)
            cv2.putText(out, "solitude.py   running   %d flakes" % self.n, (8, out.shape[0] - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, .42, (150, 200, 170), 1, cv2.LINE_AA)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", help="cikti dosyasi (.mp4 veya .gif)")
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--scale", type=int, default=6)
    ap.add_argument("--flakes", type=int, default=420)
    ap.add_argument("--hud", action="store_true")
    a = ap.parse_args()

    scene = Scene(a.flakes)
    dt = 1.0 / a.fps

    if a.save:
        n = int(a.seconds * a.fps)
        frames = [scene.render(i * dt, dt, a.scale, a.hud) for i in range(n)]       # RGB
        if a.save.lower().endswith(".gif"):
            ims = [Image.fromarray(f) for f in frames]
            ims[0].save(a.save, save_all=True, append_images=ims[1:], duration=int(1000 / a.fps), loop=0)
        else:
            h, w = frames[0].shape[:2]
            vw = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (w, h))
            for f in frames:
                vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
            vw.release()
        print("kaydedildi:", a.save)
        return

    t0 = last = time.time()
    while True:
        now = time.time()
        frame = scene.render(now - t0, min(now - last, .05), a.scale, a.hud)
        last = now
        cv2.imshow("solitude", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        if cv2.waitKey(max(1, int(1000 / a.fps) - int((time.time() - now) * 1000))) & 0xFF in (27, ord("q")):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()