# REQUIRES: x86
## Demotion composes with GOT partitioning and range-extension thunks when the
## image is larger than 2GiB: a large function reached through a 32-bit field
## moves next to its user and is called directly from there, the large code
## left behind reaches it through a thunk and a GOT partition, and a demoted
## variable is reached directly from small code and through the GOT partition
## from large code.

# RUN: llvm-mc -filetype=obj -triple=x86_64 %s -o %t.o

# RUN: ld.lld -z nolrodata-after-bss --fatal-warnings %t.o -o %t
# RUN: llvm-objdump -d --no-print-imm-hex --no-show-raw-insn %t | FileCheck %s
# RUN: llvm-objdump -t %t | FileCheck %s --check-prefix=SYM
# RUN: llvm-readelf -SW %t | FileCheck %s --check-prefix=SEC

# RUN: ld.lld -z nolrodata-after-bss --fatal-warnings -pie %t.o -o %t.pie
# RUN: llvm-objdump -d --no-print-imm-hex --no-show-raw-insn %t.pie | FileCheck %s
# RUN: llvm-objdump -t %t.pie | FileCheck %s --check-prefix=SYM

# CHECK:      Disassembly of section .ltext:
# CHECK:      <__X86_64Thunk_lea_target>:
# CHECK-NEXT:   jmpq *{{.*}}(%rip)
# CHECK:      <__X86_64Thunk__start>:
# CHECK-NEXT:   jmpq *{{.*}}(%rip)
# CHECK:      <far>:
# CHECK-NEXT:   callq {{.*}} <__X86_64Thunk__start>
# CHECK-NEXT:   callq {{.*}} <__X86_64Thunk_lea_target>
## The GOT entry of the demoted variable is in the GOT partition.
# CHECK-NEXT:   movq {{.*}}(%rip), %rax
# CHECK:      Disassembly of section .text:
# CHECK:      <__X86_64Thunk_far>:
# CHECK-NEXT:   jmpq *{{.*}}(%rip)
# CHECK:      <_start>:
# CHECK-NEXT:   callq {{.*}} <__X86_64Thunk_far>
# CHECK-NEXT:   callq {{.*}} <lea_target>
# CHECK-NEXT:   leaq {{.*}}(%rip), %rax {{.*}} <lea_target>
# CHECK-NEXT:   movl {{.*}}(%rip), %eax {{.*}} <dvar>
# CHECK:      <lea_target>:
# CHECK-NEXT:   callq {{.*}} <__X86_64Thunk_far>

# SYM-DAG: .text {{[0-9a-f]+}} _start{{$}}
# SYM-DAG: .ltext {{[0-9a-f]+}} far{{$}}
# SYM-DAG: .text {{[0-9a-f]+}} lea_target{{$}}
# SYM-DAG: .data {{[0-9a-f]+}} dvar{{$}}
# SYM-DAG: .ldata {{[0-9a-f]+}} keep{{$}}

# SEC:     .ltext       PROGBITS {{.*}} AXl
# SEC:     .got.ltext.0 PROGBITS {{.*}} WAl
# SEC:     .ltext.1     NOBITS   {{[0-9a-f]+}} {{[0-9a-f]+}} 80000000 00 AXl
# SEC:     .text        PROGBITS {{.*}} AX
# SEC:     .data        PROGBITS {{.*}} WA
# SEC:     .ldata       PROGBITS {{.*}} WAl

.text
.globl _start
.type _start, @function
_start:
  call far
  call lea_target
  leaq lea_target(%rip), %rax
  movl dvar(%rip), %eax
  ret

.section .ltext.far, "axl"
.globl far
.type far, @function
far:
  call _start
  call lea_target
  movq dvar@GOTPCREL(%rip), %rax
  ret

.section .ltext.lea_target, "axl"
.globl lea_target
.type lea_target, @function
lea_target:
  call far
  ret

.section .ltext.pad, "axl", @nobits
.space 0x80000000

.section .ldata.dvar, "awl"
.globl dvar
dvar:
  .long 1

## Only referenced through a 64-bit field, so it stays large.
.section .ldata.keep, "awl"
.globl keep
keep:
  .long 2

.data
  .quad keep
