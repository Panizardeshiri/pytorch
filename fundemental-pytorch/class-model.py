# # Sequentioal vs. class

# #  The very first consepts of classes in python
# class MyClass:
#   x = 5

# p1 = MyClass()
# print(p1.x)

# # class MyClass:: This line defines a new class named MyClass.

# # x = 5: This is a class attribute—a variable that belongs to the class itself. All objects (instances) created from MyClass will share this attribute.

# # p1 = MyClass(): This line instantiates the MyClass class, creating a new object (an instance) named p1. Think of the class as a cookie cutter and the object as the cookie.

# # print(p1.x): This line accesses the x attribute of the p1 object and prints its value, which is 5.

# # The application of self
# class Enrollment():
   
#    def personalinfo(self,name,age):
#       self.name = name
#       self.age = age



# # complete example of oop
# class Enrollment:
    
#     def __init__(self, name, age):
#         """Initializes the student's personal information."""
#         self.name = name
#         self.age = age
#         self.enrolled_courses = []

#     def enroll_in_course(self, course_name):
#         """Adds a new course to the student's enrollment list."""
#         self.enrolled_courses.append(course_name)
#         print(f"{self.name} has enrolled in {course_name}.")

#     def display_info(self):
#         """Prints the student's personal and enrollment details."""
#         print("\n--- Student Information ---")
#         print(f"Name: {self.name}")
#         print(f"Age: {self.age}")
#         print(f"Enrolled Courses: {', '.join(self.enrolled_courses) if self.enrolled_courses else 'None'}")
#         print("---------------------------\n")

# # Creating an instance
# student2 = Enrollment("Bob", 22)

# # Using the methods to define behavior
# student2.enroll_in_course("Calculus I")
# student2.enroll_in_course("Introduction to Python")

# # Displaying the final information
# student2.display_info()

# create a class for exam results
class Result():
   
   def __init__(self,name,age,level):
      self.name = name
      self.age = age
      self.level = level
    #   print(f'{self.name} of the age {self.age} in level {self.level}.')

   def check_pass_fail(self,grade):
      
      self.grade = grade
      if self.grade >= 80:
         print(f'{self.name} of the age {self.age} in level {self.level} is passed.')
      else:
         print(f'{self.name} of the age {self.age} in level {self.level} is failed.')
         
      

R1 = Result('sara',12,2)
s1 = R1.check_pass_fail(70)
R2 = Result

    