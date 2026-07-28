.syntax unified
    .thumb
    .global _start
    .type _start, %function
_start:
    bl main
    movs r7, #1      @ __NR_exit
    movs r0, #0      @ exit status 0
    svc 0
_hang:              @ safety net only, should never be reached
    b _hang
    .size _start, . - _start