import math
class Circle:
    @property
    def radius(self):
        return self._radius
    @radius.setter
    def radius(self, value):
        if value < 0:
            raise ValueError("Radius shall be non-negative")
        self._radius = value
    def __init__(self, radius=1):
        self.radius = radius    
    def get_area(self):
        return math.pi * self.radius ** 2   
    def __str__(self):
        return f"Circle(radius={self.radius})"