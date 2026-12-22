from point import Point
from circle import Circle
from cylinder import Cylinder
p1 = Point(1, 2)
p2 = Point(4, 6)
c1 = Circle(3)
cy= Cylinder(3, 5)

print("p1 + p2 =", p1 + p2)
print("p1 * 3 =", p1 * 3)
print(f"Distance between p1 and p2 = {p1.distance(p2):.2f}")
print(f"Area of circle = {c1.get_area():.2f}")
print(f"Surface Area of cylinder = {cy.get_area():.2f}")
print(f"Volume of cylinder = {cy.get_volume():.2f}")

try:
    c2 = Circle(-1)
except ValueError as e:
    print(f"Error: {e}")
