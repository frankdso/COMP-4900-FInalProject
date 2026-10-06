"""Continuous contact checks prevent entities passing through each other."""


class CollisionManager:
    @staticmethod
    def isContact(pacmanBefore: tuple[float, float], pacmanAfter: tuple[float, float],
                  ghostBefore: tuple[float, float], ghostAfter: tuple[float, float]) -> bool:
        """Check minimum relative separation across a step, with legacy radius 10."""
        start = tuple(p - g for p, g in zip(pacmanBefore, ghostBefore))
        end = tuple(p - g for p, g in zip(pacmanAfter, ghostAfter))
        delta = tuple(b - a for a, b in zip(start, end))
        lengthSquared = sum(value * value for value in delta)
        fraction = 0 if lengthSquared == 0 else max(0, min(1, -sum(a * d for a, d in zip(start, delta)) / lengthSquared))
        return sum((a + fraction * d) ** 2 for a, d in zip(start, delta)) <= 100
