; First-party compiler ABI support; distributed as part of the binary core only.
; Windows x64 __chkstk ABI: RAX is the allocation size and must be preserved.
; Only R10, R11 and flags may change. Do not move RSP or skip guard pages.
; MASM is required because MSVC x64 C has no naked/inline-assembly functions.
OPTION CASEMAP:NONE
PUBLIC coker_platform_stack_probe
.code
coker_platform_stack_probe PROC
    lea r11, [rsp + 8]
    mov r10, rax
    cmp r10, 1000h
    jbe probe_tail
probe_pages:
    sub r11, 1000h
    test BYTE PTR [r11], 0
    sub r10, 1000h
    cmp r10, 1000h
    ja probe_pages
probe_tail:
    sub r11, r10
    test BYTE PTR [r11], 0
    ret
coker_platform_stack_probe ENDP
END
