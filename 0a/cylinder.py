from circle import Circle


class Cylinder(Circle):
    def __init__(self, radius=1, height=1):
        super().__init__(radius)
        self.height = height

    def get_area(self):
        return 2 * super().get_area() + 2 * 3.14159 * self.radius * self.height

    def get_volume(self):
        return super().get_area() * self.height