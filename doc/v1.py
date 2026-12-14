#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simulation de corps rigides 2D avec pygame, d'après le cours CS5643
"11 Rigid body motion" (Steve Marschner).

Lancer :   pip install pygame   puis   python rigid_body.py

Contrôles
---------
 clic gauche   : crée un rectangle à la position de la souris
 clic droit    : donne une impulsion vers le haut au point cliqué (voir diapo "Impulses" :
                 Δv = j/m  et  Δω = I⁻¹ (r' × j) -> un coup décentré fait tourner le corps)
 ↑ / ↓         : coefficient de restitution c_r  +/- 0.1
 ← / →         : coefficient de friction mu      +/- 0.1
 ESPACE        : pause     S : avance d'une frame en pause
 C             : affiche / cache les points de contact et les normales
 R             : réinitialise la scène     ÉCHAP : quitter

Correspondance avec le cours
----------------------------
 - Body            : état (x, theta, v, omega), masse m, inertie I, énergie cinétique
 - Body.apply_impulse : v+ = v- + j/m ;  omega+ = omega- + I^-1 (r' x j)
 - Contact         : collision par impulsion, gamma = -(1 + c_r) * m_eff * v_n^-
                     m_eff^-1 = 1/ma + 1/mb + (ra x n)^2/Ia + (rb x n)^2/Ib
                     (le sol / les murs sont un "corps" de masse infinie : 1/m = 1/I = 0,
                      ce qui redonne exactement la formule corps-obstacle)
 - best_separation / polygon_contacts : séparation par axes (arêtes de référence,
                     sommets incidents) pour les polygones convexes
"""
import math
import random

import pygame
from pygame.math import Vector2 as V2

# ----------------------------------------------------------------------------
# Paramètres
# ----------------------------------------------------------------------------
WIDTH, HEIGHT = 1000, 700
GROUND_Y = 630                 # y du sol (l'axe y de l'écran pointe vers le bas)
GRAVITY = V2(0, 900)           # pixels / s^2
FPS = 60
SUBSTEPS = 4                   # sous-pas de simulation par frame
SOLVER_ITERS = 10              # itérations du solveur d'impulsions
REST_THRESHOLD = 40.0          # sous cette vitesse normale, pas de rebond (évite le jitter)
SLOP = 0.5                     # pénétration tolérée (px)
BAUMGARTE = 0.2                # fraction de pénétration corrigée par pas
DENSITY = 0.01                 # masse par pixel^2


class Params:
    cr = 0.4                   # restitution
    mu = 0.5                   # friction de Coulomb
    debug = True
    paused = False


def cross(a, b):
    """Produit vectoriel 2D (scalaire) a x b."""
    return a.x * b.y - a.y * b.x


def w_cross(w, r):
    """omega x r pour une vitesse angulaire scalaire (= omega * perp(r))."""
    return V2(-w * r.y, w * r.x)


# ----------------------------------------------------------------------------
# Corps rigides
# ----------------------------------------------------------------------------
class StaticBody:
    """Obstacle fixe : masse et inertie infinies."""
    inv_m = 0.0
    inv_I = 0.0

    def __init__(self):
        self.x = V2(0, 0)
        self.v = V2(0, 0)
        self.omega = 0.0

    def velocity_at(self, r):
        return V2(0, 0)

    def apply_impulse(self, j, r):
        pass


STATIC = StaticBody()


class Body:
    """Corps rigide polygonal convexe. L'origine locale est le centre de masse."""

    def __init__(self, pos, local_verts, mass, inertia, angle=0.0, color=(200, 200, 200)):
        self.x = V2(pos)                       # position du centre de masse
        self.theta = angle                     # rotation (R = [[c,-s],[s,c]])
        self.v = V2(0, 0)                      # vitesse linéaire
        self.omega = 0.0                       # vitesse angulaire
        self.local = [V2(p) for p in local_verts]
        self.m, self.I = mass, inertia
        self.inv_m, self.inv_I = 1.0 / mass, 1.0 / inertia
        self.radius = max(p.length() for p in self.local)
        self.color = color
        self.update_cache()

    @classmethod
    def box(cls, pos, w, h, angle=0.0, density=DENSITY, color=None):
        m = density * w * h
        inertia = m * (w * w + h * h) / 12.0   # rectangle plein autour de son centre
        verts = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
        if color is None:
            color = pygame.Color(0)
            color.hsva = (random.uniform(0, 360), 55, 95, 100)
        return cls(pos, verts, m, inertia, angle, color)

    def update_cache(self):
        """Recalcule sommets et normales sortantes dans le repère monde."""
        c, s = math.cos(self.theta), math.sin(self.theta)
        self.verts = [self.x + V2(c * p.x - s * p.y, s * p.x + c * p.y) for p in self.local]
        n = len(self.verts)
        self.normals = []
        for i in range(n):
            p0, p1 = self.verts[i], self.verts[(i + 1) % n]
            t = p1 - p0
            nrm = V2(t.y, -t.x).normalize()
            if nrm.dot((p0 + p1) / 2 - self.x) < 0:      # force la normale vers l'extérieur
                nrm = -nrm
            self.normals.append(nrm)

    def velocity_at(self, r):
        """Vitesse du point à l'offset r du centre de masse : v + omega x r."""
        return self.v + w_cross(self.omega, r)

    def apply_impulse(self, j, r):
        """Impulsion j appliquée au point d'offset r (r' = r - x dans le cours)."""
        self.v += j * self.inv_m
        self.omega += self.inv_I * cross(r, j)

    def kinetic_energy(self):
        return 0.5 * self.m * self.v.length_squared() + 0.5 * self.I * self.omega ** 2

    def contains(self, p):
        return all(n.dot(p - v) <= 0 for n, v in zip(self.normals, self.verts))


# ----------------------------------------------------------------------------
# Contacts (collision par impulsion)
# ----------------------------------------------------------------------------
class Contact:
    """
    Contact entre a et b au point p. n est la normale unitaire qui pointe de b vers a
    (vn < 0  <=>  a et b se rapprochent). Impulsion j = gamma * n sur a, -j sur b.
    """

    def __init__(self, a, b, point, n, depth):
        self.a, self.b = a, b
        self.p, self.n, self.depth = V2(point), V2(n), depth
        self.t = V2(-n.y, n.x)                     # tangente (friction)
        self.ra, self.rb = self.p - a.x, self.p - b.x

        def inv_mass(d):                           # 1/m_eff dans la direction d
            return (a.inv_m + b.inv_m
                    + cross(self.ra, d) ** 2 * a.inv_I
                    + cross(self.rb, d) ** 2 * b.inv_I)

        self.m_eff_n = 1.0 / inv_mass(self.n)
        self.m_eff_t = 1.0 / inv_mass(self.t)
        self.jn = 0.0                              # impulsions accumulées
        self.jt = 0.0
        vn = self.rel_vel().dot(self.n)            # v_n^- (avant collision)
        # hypothèse de restitution : v_n^+ = -c_r * v_n^-
        self.bounce = -Params.cr * vn if vn < -REST_THRESHOLD else 0.0

    def rel_vel(self):
        return self.a.velocity_at(self.ra) - self.b.velocity_at(self.rb)

    def apply(self, j):
        self.a.apply_impulse(j, self.ra)
        self.b.apply_impulse(-j, self.rb)

    def solve(self):
        # --- impulsion normale : gamma = m_eff * (v_n^+ cible - v_n)
        #     pour le 1er passage : gamma = -(1 + c_r) m_eff v_n^-   (formule du cours)
        vn = self.rel_vel().dot(self.n)
        new_jn = max(0.0, self.jn + self.m_eff_n * (self.bounce - vn))
        d = new_jn - self.jn
        self.jn = new_jn
        self.apply(d * self.n)
        # --- friction de Coulomb (extension du cours) : |jt| <= mu * jn
        if Params.mu > 0:
            vt = self.rel_vel().dot(self.t)
            lim = Params.mu * self.jn
            new_jt = max(-lim, min(lim, self.jt - self.m_eff_t * vt))
            d = new_jt - self.jt
            self.jt = new_jt
            self.apply(d * self.t)


# ----------------------------------------------------------------------------
# Détection de collision : plans (sol, murs) et polygones convexes (SAT)
# ----------------------------------------------------------------------------
def plane_contacts(body, point, n):
    """Corps vs demi-plan (point, normale sortante n) : un contact par sommet enfoncé."""
    out = []
    for v in body.verts:
        d = n.dot(v - point)                       # distance signée au plan
        if d < 0:
            out.append(Contact(body, STATIC, v - n * d, n, -d))
    return out


def best_separation(P, Q):
    """
    separation(P -> Q) : max sur les arêtes e de P de  min_v distance(e -> v), v sommet de Q.
    Retourne (séparation, indice de l'arête de référence).
    """
    best, best_e = -math.inf, 0
    for i, (n, p0) in enumerate(zip(P.normals, P.verts)):
        s = min(n.dot(v - p0) for v in Q.verts)
        if s > best:
            best, best_e = s, i
    return best, best_e


def polygon_contacts(A, B):
    """Contacts entre deux polygones convexes (normale de B vers A)."""
    sA, eA = best_separation(A, B)
    if sA > 0:
        return []                                  # axe séparateur trouvé
    sB, eB = best_separation(B, A)
    if sB > 0:
        return []
    if sA >= sB:                                   # arête de référence sur A, sommets incidents sur B
        ref, inc, e, n = A, B, eA, -A.normals[eA]
    else:                                          # arête de référence sur B, sommets incidents sur A
        ref, inc, e, n = B, A, eB, B.normals[eB]
    p0, nr = ref.verts[e], ref.normals[e]
    dists = [nr.dot(v - p0) for v in inc.verts]
    dmin = min(dists)
    # le sommet incident le plus profond (+ éventuellement un 2e pour un contact face/face)
    return [Contact(A, B, v, n, -d) for v, d in zip(inc.verts, dists) if d <= dmin + 2.0]


# ----------------------------------------------------------------------------
# Monde
# ----------------------------------------------------------------------------
class World:
    def __init__(self):
        # (point sur le plan, normale sortante) : sol, mur gauche, mur droit
        self.planes = [(V2(0, GROUND_Y), V2(0, -1)), (V2(0, 0), V2(1, 0)), (V2(WIDTH, 0), V2(-1, 0))]
        self.bodies, self.contacts = [], []
        self.reset()

    def reset(self):
        self.bodies = [
            Body.box((300, 200), 80, 80, angle=math.pi / 4),    # tombe sur un coin
            Body.box((560, 300), 140, 50, angle=0.3),
            Body.box((800, 150), 60, 60),
        ]
        self.contacts = []

    def step(self, dt):
        # 1. forces : la gravité s'applique au centre de masse (pas de couple)
        for b in self.bodies:
            b.v += GRAVITY * dt

        # 2. détection
        contacts = []
        for b in self.bodies:
            for point, n in self.planes:
                contacts += plane_contacts(b, point, n)
        for i in range(len(self.bodies)):
            for j in range(i + 1, len(self.bodies)):
                A, B = self.bodies[i], self.bodies[j]
                if (A.x - B.x).length_squared() <= (A.radius + B.radius) ** 2:
                    contacts += polygon_contacts(A, B)

        # 3. correction de pénétration (positions)
        for c in contacts:
            k = c.a.inv_m + c.b.inv_m
            corr = max(c.depth - SLOP, 0.0) * BAUMGARTE / k
            c.a.x += c.n * (corr * c.a.inv_m)
            c.b.x -= c.n * (corr * c.b.inv_m)

        # 4. impulsions de collision (vitesses)
        for _ in range(SOLVER_ITERS):
            for c in contacts:
                c.solve()

        # 5. intégration (Euler semi-implicite)
        for b in self.bodies:
            b.x += b.v * dt
            b.theta += b.omega * dt
            b.update_cache()
        self.contacts = contacts

    def body_at(self, p):
        for b in reversed(self.bodies):
            if b.contains(p):
                return b
        return None


# ----------------------------------------------------------------------------
# Affichage / boucle principale
# ----------------------------------------------------------------------------
def draw(screen, font, world):
    screen.fill((24, 26, 33))
    pygame.draw.rect(screen, (60, 64, 78), (0, GROUND_Y, WIDTH, HEIGHT - GROUND_Y))
    pygame.draw.line(screen, (150, 155, 175), (0, GROUND_Y), (WIDTH, GROUND_Y), 3)

    for b in world.bodies:
        pts = [tuple(v) for v in b.verts]
        pygame.draw.polygon(screen, b.color, pts)
        pygame.draw.polygon(screen, (20, 20, 20), pts, 2)
        mid = (b.verts[0] + b.verts[1]) / 2           # marque l'orientation (arête 0)
        pygame.draw.line(screen, (20, 20, 20), b.x, mid, 2)
        pygame.draw.circle(screen, (20, 20, 20), b.x, 4)

    if Params.debug:
        for c in world.contacts:
            pygame.draw.circle(screen, (255, 60, 60), c.p, 5)
            pygame.draw.line(screen, (60, 255, 120), c.p, c.p + c.n * 25, 2)

    energy = sum(b.kinetic_energy() for b in world.bodies)
    lines = [
        f"c_r (restitution) = {Params.cr:.1f}   mu (friction) = {Params.mu:.1f}   [fleches]",
        f"Ek totale = {energy:,.0f}   corps = {len(world.bodies)}   contacts = {len(world.contacts)}",
        "clic G: rectangle | clic D: impulsion | ESPACE: pause | C: debug | R: reset",
    ]
    for i, text in enumerate(lines):
        screen.blit(font.render(text, True, (225, 225, 235)), (12, 10 + 20 * i))
    if Params.paused:
        screen.blit(font.render("PAUSE", True, (255, 200, 80)), (WIDTH - 80, 10))
    pygame.display.flip()


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Corps rigides 2D - pygame")
    font = pygame.font.SysFont("consolas,menlo,monospace", 16)
    clock = pygame.time.Clock()
    world = World()

    running = True
    while running:
        single_step = False
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    running = False
                elif e.key == pygame.K_SPACE:
                    Params.paused = not Params.paused
                elif e.key == pygame.K_s:
                    single_step = True
                elif e.key == pygame.K_c:
                    Params.debug = not Params.debug
                elif e.key == pygame.K_r:
                    world.reset()
                elif e.key == pygame.K_UP:
                    Params.cr = min(1.0, round(Params.cr + 0.1, 1))
                elif e.key == pygame.K_DOWN:
                    Params.cr = max(0.0, round(Params.cr - 0.1, 1))
                elif e.key == pygame.K_RIGHT:
                    Params.mu = min(2.0, round(Params.mu + 0.1, 1))
                elif e.key == pygame.K_LEFT:
                    Params.mu = max(0.0, round(Params.mu - 0.1, 1))
            elif e.type == pygame.MOUSEBUTTONDOWN:
                p = V2(e.pos)
                if e.button == 1 and p.y < GROUND_Y - 20:
                    world.bodies.append(Body.box(p, random.uniform(40, 110),
                                                 random.uniform(30, 90),
                                                 angle=random.uniform(0, math.pi)))
                elif e.button == 3:
                    b = world.body_at(p)
                    if b:
                        j = V2(0, -1) * (b.m * 400)          # impulsion j
                        b.apply_impulse(j, p - b.x)          # r' = p - x

        if not Params.paused or single_step:
            dt = 1.0 / (FPS * SUBSTEPS)
            for _ in range(SUBSTEPS):
                world.step(dt)

        draw(screen, font, world)
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
