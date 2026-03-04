// add.c  (x86-64 Linux, gem5 X86 SE 常用)
static volatile int x = 1;
static volatile int y = 2;
static volatile long z = 0;

__attribute__((noreturn)) void _start(void) {
    // 两次读 + 一次写（volatile 强制走内存）
    z = x + y;

    // exit(status) 系统调用：rax=60, rdi=status
    long status = (z == 3) ? 0 : 1;
    asm volatile(
        "mov $60, %%rax \n"
        "mov %0,  %%rdi \n"
        "syscall          \n"
        :
        : "r"(status)
        : "rax", "rdi", "rcx", "r11", "memory"
    );

    __builtin_unreachable();
}

//gcc -O0 -nostdlib -static -fno-pie -no-pie add.c -o add