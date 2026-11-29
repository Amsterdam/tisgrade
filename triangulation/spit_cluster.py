"""Splits een Centroid als de kijkrichtingen van zijn ObjectAnnotations niet
binnen een maximale kijkshoek passen.

Aanpak (O(n log n) voor sorteren):
1. Normaliseer hoeken naar [0, 360) en sorteer.
2. Draai de lijst zodat die begint direct na de grootste (circulaire) gap.
   Dat geeft de kleinste boog die alle hoeken bedekt en lost wraparound op.
3. Is de boog te groot? Knip dan bij de grootste interne gap en herhaal
   (iteratief, dus geen recursielimiet).

Publieke functies:
- cluster_split(centroid, max_viewing_angle)  -> list[Centroid]
- split_angles(angles, max_viewing_angle)     -> list[list[float]]  (losse hoeken)
- circular_span(angles)                       -> float
"""


def _to_float_angle(a):
    """Zet numpy-scalars om naar Python-types, zonder floats af te kappen."""
    return a.item() if hasattr(a, "item") else a


def _direction(annotation):
    """Lees direction_deg van een ObjectAnnotation (werkt voor method of property)."""
    d = annotation.direction_deg
    return d() if callable(d) else d


def _check_limit(max_viewing_angle):
    if max_viewing_angle < 0:
        raise ValueError("max_viewing_angle must be >= 0")


def circular_span(angles):
    """Kleinste boog (in graden) die alle hoeken bedekt."""
    a = sorted(_to_float_angle(x) % 360 for x in angles)
    if len(a) < 2:
        return 0.0
    gaps = [a[i + 1] - a[i] for i in range(len(a) - 1)]
    gaps.append(a[0] + 360 - a[-1])  # wrap-around gap
    return 360 - max(gaps)


def _split_pairs(pairs, max_viewing_angle):
    """Splits (hoek, payload)-paren in groepen met een boog <= max_viewing_angle.

    De hoeken moeten al in [0, 360) liggen. Retourneert een lijst groepen met
    alleen de payloads, in circulaire volgorde vanaf de beginhoek.
    """
    _check_limit(max_viewing_angle)
    pairs = sorted(pairs, key=lambda p: p[0])  # stabiel: gelijke hoeken houden hun volgorde
    n = len(pairs)
    if n == 0:
        return []
    if n == 1:
        return [[pairs[0][1]]]

    a = [p[0] for p in pairs]

    # Start direct na de grootste gap (inclusief wrap-around gap)
    gaps = [a[i + 1] - a[i] for i in range(n - 1)]
    gaps.append(a[0] + 360 - a[-1])
    start = (gaps.index(max(gaps)) + 1) % n
    rotated = pairs[start:] + pairs[:start]
    offsets = [(p[0] - rotated[0][0]) % 360 for p in rotated]

    # Gap tussen buren in de gedraaide (lineaire) volgorde
    lin_gaps = [offsets[i + 1] - offsets[i] for i in range(n - 1)]

    result = []
    stack = [(0, n - 1)]  # inclusieve indexbereiken; linker helft wordt eerst verwerkt
    while stack:
        lo, hi = stack.pop()
        if lo == hi or offsets[hi] - offsets[lo] <= max_viewing_angle:
            result.append([p[1] for p in rotated[lo:hi + 1]])
            continue

        # Grootste gap in [lo, hi); bij gelijke gaps de gap het dichtst bij het midden
        mid = (lo + hi - 1) / 2
        cut = max(
            range(lo, hi),
            key=lambda i: (lin_gaps[i], -abs(i - mid)),
        )
        stack.append((cut + 1, hi))
        stack.append((lo, cut))

    return result


def split_angles(angles, max_viewing_angle):
    """Splits een lijst losse hoeken in groepen met een boog <= max_viewing_angle.

    Retourneert lijsten hoeken in [0, 360), gesorteerd op de beginhoek.
    """
    norm = [_to_float_angle(x) % 360 for x in angles]
    groups = _split_pairs([(x, x) for x in norm], max_viewing_angle)
    return sorted(groups, key=lambda g: g[0])


def _default_new_centroid(original):
    """Maak een nieuwe, lege centroid van hetzelfde type en met hetzelfde Cluster."""
    return type(original)(original.get_original_cluster())


def cluster_split(centroid, max_viewing_angle, new_centroid=None):
    """Splits een Centroid als de richtingen van zijn ObjectAnnotations niet
    binnen max_viewing_angle passen.

    Parameters
    ----------
    centroid:
        Centroid met get_object_annotations() en add_object_annotation().
    max_viewing_angle:
        Maximale boog (graden) die de richtingen van één centroid mogen beslaan.
    new_centroid:
        Optioneel. Callable ``new_centroid(original) -> Centroid`` die een NIEUWE,
        lege centroid maakt. Standaard:
        ``type(original)(original.get_original_cluster())``.
        Wordt alleen aangeroepen als er daadwerkelijk gesplitst wordt.

    Returns
    -------
    list[Centroid]
        ``[centroid]`` (het originele object, ongewijzigd) als er niet gesplitst
        hoeft te worden, anders twee of meer nieuwe centroids die samen alle
        ObjectAnnotations bevatten (elke annotation precies één keer).
    """
    _check_limit(max_viewing_angle)

    annotations = list(centroid.get_object_annotations())
    if len(annotations) < 2:
        return [centroid]

    # Payload = index, zodat dubbele hoeken netjes bij de juiste annotation blijven
    pairs = [(_to_float_angle(_direction(a)) % 360, i) for i, a in enumerate(annotations)]
    groups = _split_pairs(pairs, max_viewing_angle)

    if len(groups) == 1:
        return [centroid]

    if new_centroid is None:
        new_centroid = _default_new_centroid

    # Vaste volgorde: sorteer op de plek van de eerste annotation in de invoer
    groups.sort(key=min)

    result = []
    for group in groups:
        fresh = new_centroid(centroid)
        for i in sorted(group):  # originele volgorde van de annotations behouden
            fresh.add_object_annotation(annotations[i])
        result.append(fresh)
    return result


if __name__ == "__main__":
    angles = [0, 15, 30, 45, 60, 75, 90, 120, 135, 150, 165, 180]
    for i, group in enumerate(split_angles(angles, 150), start=1):
        print(f"Cluster {i}: {group} (bereik: {circular_span(group):.1f}°)")
