NAME=sde
include ../../Makefile_comp_tests.target
INCLUDE += -I$(datadir)/sde_lib -I..

cray_compilers := ftn% crayftn%
flang_compilers := flang% armflang% amdflang%
gnu_compilers := gfortran%
intel_compilers := ifort% ifx%
nvidia_compilers := nvfortran% pgf%
ifneq ($(filter $(cray_compilers), $(notdir $(F77))),)
    F90FLAGS += $(FFLAGS) -ffree -m 3
else ifneq ($(filter $(flang_compilers), $(notdir $(F77))),)
    F90FLAGS += $(FFLAGS) -ffree-form
else ifneq ($(filter $(gnu_compilers), $(notdir $(F77))),)
    F90FLAGS += $(FFLAGS) -ffree-form -ffree-line-length-none -Wall
else ifneq ($(filter $(intel_compilers), $(notdir $(F77))),)
    F90FLAGS += $(FFLAGS) -free -warn all
else ifneq ($(filter $(nvidia_compilers), $(notdir $(F77))),)
    F90FLAGS += $(FFLAGS) -Mfree -Minform=warn
endif
F90 ?= $(F77)

CFLAGS +=-g
CXXFLAGS +=-g -std=c++11

ifeq ($(BUILD_LIBSDE_STATIC),yes)
	LD_STATIC_FLAGS = $(LDFLAGS) $(datadir)/libpapi.a $(datadir)/libsde.a
	LIBSDE=yes
endif

ifeq ($(BUILD_LIBSDE_SHARED),yes)
        sdeLDFLAGS = $(LDFLAGS) -Llib -L$(datadir)
        ifeq ($(CPU_ENABLED),yes)
            sdeLDFLAGS += -L$(datadir)/libpfm4/lib -lpapi -lpfm -lsde
        else
            sdeLDFLAGS += -lpapi -lsde
        endif
	LIBSDE=yes
else
	sdeLDFLAGS = $(LD_STATIC_FLAGS)
endif

SDE_F08_API=../sde_F.F90

ifeq ($(LIBSDE),yes)
	TESTS = Minimal_Test Minimal_Test++ Simple_Test Simple2_Test Simple2_NoPAPI_Test Simple2_Test++ Recorder_Test Recorder_Test++ Created_Counter_Test Created_Counter_Test++ Overflow_Test Counting_Set_Simple_Test Counting_Set_MemLeak_Test Counting_Set_Simple_Test++ Counting_Set_MemLeak_Test++

ifeq ($(BUILD_LIBSDE_STATIC),yes)
	TESTS += Overflow_Static_Test
endif

ifeq ($(ENABLE_FORTRAN_TESTS),yes)
    TESTS += sde_test_f08
endif
endif

sde_tests: \
	$(shell mkdir -p lib) \
	$(TESTS)


################################################################################
## Minimal test
prfx=Minimal

Minimal_Test: $(prfx)/Minimal_Test.c
	$(CC) $< -o $@ $(INCLUDE) $(CFLAGS) $(UTILOBJS) $(sdeLDFLAGS)

Minimal_Test++: $(prfx)/Minimal_Test++.cpp
	$(CXX) $< -o $@ $(INCLUDE) $(CXXFLAGS) $(UTILOBJS) $(sdeLDFLAGS)

################################################################################
## Simple test
prfx=Simple

lib/libSimple.so: $(prfx)/Simple_Lib.c
	$(CC) -shared -Wall -fPIC $(CFLAGS) $(INCLUDE) -o $@ $^

Simple_Test: $(prfx)/Simple_Driver.c lib/libSimple.so
	$(CC) $< -o $@ $(INCLUDE) $(CFLAGS) $(UTILOBJS) -lSimple $(sdeLDFLAGS) -lm

################################################################################
## Simple2 test
prfx=Simple2

lib/libSimple2.so: $(prfx)/Simple2_Lib.c
	$(CC) -shared -Wall -fPIC $(CFLAGS) $(INCLUDE) -o $@ $^

Simple2_Test: $(prfx)/Simple2_Driver.c lib/libSimple2.so
	$(CC) $< -o $@ $(INCLUDE) $(CFLAGS) $(UTILOBJS) -lSimple2 $(sdeLDFLAGS) -lm

Simple2_NoPAPI_Test: $(prfx)/Simple2_NoPAPI_Driver.c lib/libSimple2.so
	$(CC) $< -o $@ $(INCLUDE) $(CFLAGS) -Llib -lSimple2 -L$(datadir) -lsde -lm -ldl

lib/libSimple2++.so: $(prfx)/Simple2_Lib++.cpp
	$(CXX) -shared -Wall -fPIC $(CXXFLAGS) $(INCLUDE) -o $@ $^

Simple2_Test++: $(prfx)/Simple2_Driver++.cpp lib/libSimple2++.so
	$(CXX) $< -o $@ $(INCLUDE) $(CXXFLAGS) $(UTILOBJS) -lSimple2++ $(sdeLDFLAGS) -lm

################################################################################
## Recorder test
prfx=Recorder

lib/libRecorder.so: $(prfx)/Lib_With_Recorder.c
	$(CC) -shared -Wall -fPIC $(CFLAGS) $(INCLUDE) -o $@ $^

Recorder_Test: $(prfx)/Recorder_Driver.c lib/libRecorder.so
	$(CC) $< -o $@ $(INCLUDE) $(CFLAGS) $(UTILOBJS) -lRecorder $(sdeLDFLAGS) -lm

lib/libRecorder++.so: $(prfx)/Lib_With_Recorder++.cpp
	$(CXX) -shared -Wall -fPIC $(CXXFLAGS) $(INCLUDE) -o $@ $^

Recorder_Test++: $(prfx)/Recorder_Driver++.cpp lib/libRecorder++.so
	$(CXX) $< -o $@ $(INCLUDE) $(CXXFLAGS) $(UTILOBJS) -lRecorder++ $(sdeLDFLAGS) -lm


################################################################################
## Created Counter test
prfx=Created_Counter

lib/libCreated_Counter.so: $(prfx)/Lib_With_Created_Counter.c
	$(CC) -shared -Wall -fPIC $(CFLAGS) $(INCLUDE) -o $@ $^

lib/libCreated_Counter_static.a: $(prfx)/Lib_With_Created_Counter.c
	$(CC) -Bstatic -static -Wall $(CFLAGS) $(INCLUDE) -c -o lib/Lib_With_Created_Counter.o $^
	ar rs $@ lib/Lib_With_Created_Counter.o
	rm lib/Lib_With_Created_Counter.o

Created_Counter_Test: $(prfx)/Created_Counter_Driver.c lib/libCreated_Counter.so
	$(CC) $< -o $@ $(INCLUDE) $(CFLAGS) $(UTILOBJS) -lCreated_Counter $(sdeLDFLAGS) -lm
Overflow_Test: $(prfx)/Overflow_Driver.c lib/libCreated_Counter.so
	$(CC) $< -o $@ $(INCLUDE) $(CFLAGS) $(UTILOBJS) -lCreated_Counter $(sdeLDFLAGS) -lm
Overflow_Static_Test: $(prfx)/Overflow_Driver.c lib/libCreated_Counter_static.a
	$(CC) $< -o $@ $(INCLUDE) $(CFLAGS) $(UTILOBJS) lib/libCreated_Counter_static.a $(LD_STATIC_FLAGS)

lib/libCreated_Counter++.so: $(prfx)/Lib_With_Created_Counter++.cpp
	$(CXX) -shared -Wall -fPIC $(CXXFLAGS) $(INCLUDE) -o $@ $^

Created_Counter_Test++: $(prfx)/Created_Counter_Driver++.cpp lib/libCreated_Counter++.so
	$(CXX) $< -o $@ $(INCLUDE) $(CXXFLAGS) $(UTILOBJS) -lCreated_Counter++ $(sdeLDFLAGS) -lm

################################################################################
## Counting Set test
prfx=Counting_Set

lib/libCounting_Set++.so: $(prfx)/CountingSet_Lib++.cpp $(prfx)/cset_lib.hpp
	$(CXX) -shared -Wall -fPIC $(CXXFLAGS) $(INCLUDE) -o $@ $<

Counting_Set_MemLeak_Test++: $(prfx)/MemoryLeak_CountingSet_Driver++.cpp lib/libCounting_Set++.so
	$(CXX) $< -o $@ $(INCLUDE) $(CXXFLAGS) $(UTILOBJS) -lCounting_Set++ $(sdeLDFLAGS)

Counting_Set_Simple_Test++: $(prfx)/Simple_CountingSet_Driver++.cpp lib/libCounting_Set++.so
	$(CXX) $< -o $@ $(INCLUDE) $(CXXFLAGS) $(UTILOBJS) -lCounting_Set++ $(sdeLDFLAGS)

lib/libCounting_Set.so: $(prfx)/CountingSet_Lib.c
	$(CC) -shared -Wall -fPIC $(CFLAGS) $(INCLUDE) -o $@ $^

Counting_Set_Simple_Test: $(prfx)/Simple_CountingSet_Driver.c lib/libCounting_Set.so
	$(CC) $< -o $@ $(INCLUDE) $(CFLAGS) $(UTILOBJS) -lCounting_Set $(sdeLDFLAGS)

Counting_Set_MemLeak_Test: $(prfx)/MemoryLeak_CountingSet_Driver.c lib/libCounting_Set.so
	$(CC) $< -o $@ $(INCLUDE) $(CFLAGS) $(UTILOBJS) -lCounting_Set $(sdeLDFLAGS)

################################################################################
## Advanced test
prfx=Advanced_C+FORTRAN
rcrd_prfx=Recorder

lib/libXandria.so: $(prfx)/Xandria.F90
	$(F90) -shared -fPIC $(F90FLAGS) $(INCLUDE) -o $@ $(SDE_F08_API) $<

lib/libGamum.so: $(prfx)/Gamum.c
	$(CC) -shared -Wall -fPIC $(CFLAGS) $(INCLUDE) -o $@ $^

sde_test_f08: $(prfx)/sde_test_f08.F90 $(UTILOBJS) $(PAPILIB) lib/libXandria.so lib/libGamum.so lib/libRecorder.so
	$(F90) $< -o $@ $(INCLUDE) $(F90FLAGS) $(UTILOBJS) -lXandria -lGamum -lRecorder $(sdeLDFLAGS)

################################################################################
## Cleaning

clean:
	rm -rf *.o *.mod lib $(TESTS)
