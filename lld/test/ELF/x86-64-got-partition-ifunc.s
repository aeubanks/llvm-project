# REQUIRES: x86
## A GOT entry in a GOT partition for a non-preemptible ifunc holds the address
## computed by the resolver at startup, just like the .igot.plt entry, so it
## needs its own IRELATIVE relocation.

# RUN: llvm-mc -filetype=obj -triple=x86_64 %s -o %t.o

# RUN: ld.lld %t.o -o %t
# RUN: llvm-objdump -d --no-print-imm-hex %t > %t.txt
# RUN: llvm-readelf -S -r -x .got.ltext.0 %t >> %t.txt
# RUN: FileCheck %s < %t.txt

# RUN: ld.lld -pie %t.o -o %t.pie
# RUN: llvm-objdump -d --no-print-imm-hex %t.pie > %t.pie.txt
# RUN: llvm-readelf -S -r -x .got.ltext.0 %t.pie >> %t.pie.txt
# RUN: FileCheck %s < %t.pie.txt

# RUN: ld.lld -pie -z rel %t.o -o %t.rel
# RUN: llvm-objdump -d --no-print-imm-hex %t.rel > %t.rel.txt
# RUN: llvm-readelf -r -x .got.ltext.0 %t.rel >> %t.rel.txt
# RUN: FileCheck %s --check-prefix=REL < %t.rel.txt

## Also test when the ifunc has an IPLT entry from a direct call.
# RUN: llvm-mc --defsym=PLT=1 -filetype=obj -triple=x86_64 %s -o %t.plt.o
# RUN: ld.lld %t.plt.o -o %t.plt
# RUN: llvm-objdump -d --no-print-imm-hex %t.plt > %t.plt.txt
# RUN: llvm-readelf -r -x .got.ltext.0 %t.plt >> %t.plt.txt
# RUN: FileCheck %s --check-prefix=PLT < %t.plt.txt

## Also test calling an out-of-range ifunc via a thunk using the GOT partition.
# RUN: llvm-mc --defsym=THUNK=1 -filetype=obj -triple=x86_64 %s -o %t.thunk.o
# RUN: ld.lld -z nolrodata-after-bss -pie %t.thunk.o -o %t.thunk
# RUN: llvm-objdump -d --no-print-imm-hex %t.thunk > %t.thunk.txt
# RUN: llvm-readelf -S -r -x .got.ltext.0 %t.thunk >> %t.thunk.txt
# RUN: FileCheck %s --check-prefix=THUNK < %t.thunk.txt

# CHECK:      [[#%.16x, RESOLVER:]] <resolver>:
# CHECK:      <_start>:
# CHECK-NEXT:   movq {{.*}}(%rip), %rax # 0x[[#%x, GOT:]]
# CHECK-NEXT:   jmpq *%rax

## Primary .got is empty (size 0); the GOT partition holds the entry loaded by _start.
# CHECK:      .got PROGBITS {{.*}} 000000
# CHECK:      .got.ltext.0 PROGBITS [[#%.16x, GOT]]

## One IRELATIVE for the GOT partition entry with the resolver as the addend.
# CHECK:      Relocation section '.rela.dyn' {{.*}} contains 1 entries:
# CHECK:      [[#%.16x, GOT]] {{.*}} R_X86_64_IRELATIVE [[#%x, RESOLVER]]

## The entry must not statically hold the address of the resolver.
# CHECK:      Hex dump of section '.got.ltext.0':
# CHECK-NEXT: 0x[[#%.8x, GOT]] 00000000 00000000

# REL:        00000000000012c8 <resolver>:
# REL:        Relocation section '.rel.dyn' {{.*}} contains 1 entries:
# REL:        [[#%.16x, GOT:]] {{.*}} R_X86_64_IRELATIVE
# REL:        Hex dump of section '.got.ltext.0':
# REL-NEXT:   0x[[#%.8x, GOT]] c8120000 00000000

# PLT:        [[#%.16x, RESOLVER:]] <resolver>:
# PLT:        <_start>:
# PLT-NEXT:     movq {{.*}}(%rip), %rax # 0x[[#%x, GOT:]]
# PLT-NEXT:     jmpq *%rax

# PLT:        Relocation section '.rela.dyn' {{.*}} contains 2 entries:
# PLT:        {{.*}} R_X86_64_IRELATIVE [[#%x, RESOLVER]]
# PLT-NEXT:   [[#%.16x, GOT]] {{.*}} R_X86_64_IRELATIVE [[#%x, RESOLVER]]

# PLT:        Hex dump of section '.got.ltext.0':
# PLT-NEXT:   0x[[#%.8x, GOT]] 00000000 00000000

# THUNK:      <__X86_64Thunk_baz>:
# THUNK-NEXT:   jmpq *{{.*}}(%rip) # 0x[[#%x, GOT_BAZ:]]
# THUNK:      <_start>:
# THUNK-NEXT:   movq {{.*}}(%rip), %rax # 0x[[#%x, GOT:]]
# THUNK-NEXT:   callq 0x{{.*}} <__X86_64Thunk_baz>
# THUNK-NEXT:   jmpq *%rax
# THUNK:      [[#%.16x, RESOLVER:]] <resolver>:
# THUNK:      .got.ltext.0 PROGBITS [[#%.16x, GOT]] {{.*}} 000010
# THUNK:      .got PROGBITS {{.*}} 000000
# THUNK:      Relocation section '.rela.dyn' {{.*}} contains 3 entries:
# THUNK:      {{.*}} R_X86_64_IRELATIVE [[#%x, RESOLVER]]
# THUNK-NEXT: [[#%.16x, GOT]] {{.*}} R_X86_64_IRELATIVE [[#%x, RESOLVER]]
# THUNK-NEXT: [[#%.16x, GOT_BAZ]] {{.*}} R_X86_64_IRELATIVE [[#%x, RESOLVER]]
# THUNK:      Hex dump of section '.got.ltext.0':
# THUNK-NEXT: 0x[[#%.8x, GOT]] 00000000 00000000 00000000 00000000

.section .ltext, "axl"
.globl _start
.type _start, @function
_start:
  movq foo@GOTPCREL(%rip), %rax
.ifdef THUNK
  call baz
.endif
  jmp *%rax

.ifdef THUNK
.section .ltext.pad, "axl", @nobits
.space 0x80000000
.endif

.text
.ifdef PLT
bar:
  call foo
.endif

.globl resolver
.type resolver, @function
resolver:
  ret
.globl foo
.type foo, @gnu_indirect_function
.set foo, resolver
.ifdef THUNK
.globl baz
.type baz, @gnu_indirect_function
.set baz, resolver
.endif
