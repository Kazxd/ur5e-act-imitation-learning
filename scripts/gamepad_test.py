import pygame
pygame.init(); pygame.joystick.init()
js = pygame.joystick.Joystick(0); js.init()
print("Controller:", js.get_name(), "| axes:", js.get_numaxes(), "| buttons:", js.get_numbuttons())
print("Move sticks / pull triggers / press buttons. Ctrl+C to quit.")
last = None
while True:
    pygame.event.pump()
    axes = [round(js.get_axis(i), 1) for i in range(js.get_numaxes())]
    btns = [i for i in range(js.get_numbuttons()) if js.get_button(i)]
    if (axes, btns) != last:
        print("axes", axes, "| buttons pressed", btns)
        last = (axes, btns)
    pygame.time.wait(50)
