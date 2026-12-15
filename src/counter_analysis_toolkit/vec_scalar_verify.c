#include "vec_scalar_verify.h"

void papi_print(long long theory, FILE *fp, double values)
{
    fprintf(fp, "%lld %.5lf\n", theory, values);
}

#if defined(FP16_AVAIL) || defined(AVX512_FP16_AVAIL)
fp16_half test_fp16_scalar_VEC_24( int instr_per_loop, int EventSet, FILE *fp ){

    volatile FP16_SCALAR_TYPE r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,rA,rB,rC,rD,rE,rF;
    double values = 0.0;
    long long iterValues = 0;
    int iter;
    for (iter=0; iter<ITERS; ++iter) {

        /* Generate starting data */
        r0 = SET_VEC_SFP16(0.01);
        r1 = SET_VEC_SFP16(0.02);
        r2 = SET_VEC_SFP16(0.03);
        r3 = SET_VEC_SFP16(0.04);
        r4 = SET_VEC_SFP16(0.05);
        r5 = SET_VEC_SFP16(0.06);
        r6 = SET_VEC_SFP16(0.07);
        r7 = SET_VEC_SFP16(0.08);
        r8 = SET_VEC_SFP16(0.09);
        r9 = SET_VEC_SFP16(0.10);
        rA = SET_VEC_SFP16(0.11);
        rB = SET_VEC_SFP16(0.12);
        rC = SET_VEC_SFP16(0.13);
        rD = SET_VEC_SFP16(0.14);
        rE = SET_VEC_SFP16(0.15);
        rF = SET_VEC_SFP16(0.16);

        /* Start PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_start( EventSet );
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_start() failed: %d.\n", retval);
                return retval;
            }
        }

        /* The performance critical part */
        r0 = MUL_VEC_SFP16(r0,rC);
        r1 = ADD_VEC_SFP16(r1,rD);
        r2 = MUL_VEC_SFP16(r2,rE);
        r3 = ADD_VEC_SFP16(r3,rF);
        r4 = MUL_VEC_SFP16(r4,rC);
        r5 = ADD_VEC_SFP16(r5,rD);
        r6 = MUL_VEC_SFP16(r6,rE);
        r7 = ADD_VEC_SFP16(r7,rF);
        r8 = MUL_VEC_SFP16(r8,rC);
        r9 = ADD_VEC_SFP16(r9,rD);
        rA = MUL_VEC_SFP16(rA,rE);
        rB = ADD_VEC_SFP16(rB,rF);

        r0 = ADD_VEC_SFP16(r0,rF);
        r1 = MUL_VEC_SFP16(r1,rE);
        r2 = ADD_VEC_SFP16(r2,rD);
        r3 = MUL_VEC_SFP16(r3,rC);
        r4 = ADD_VEC_SFP16(r4,rF);
        r5 = MUL_VEC_SFP16(r5,rE);
        r6 = ADD_VEC_SFP16(r6,rD);
        r7 = MUL_VEC_SFP16(r7,rC);
        r8 = ADD_VEC_SFP16(r8,rF);
        r9 = MUL_VEC_SFP16(r9,rE);
        rA = ADD_VEC_SFP16(rA,rD);
        rB = MUL_VEC_SFP16(rB,rC);

        /* Stop PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_stop(EventSet, &iterValues);
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_stop() failed: %d.\n", retval);
                return retval;
            }
        }

        values += iterValues;

    } // end of ITERS

    values /= ITERS;

    if ( NULL != fp ) {
        papi_print(instr_per_loop, fp, values);
    }

    /* Use data so that compiler does not eliminate it when using -O2 */
    r0 = ADD_VEC_SFP16(r0,r1);
    r2 = ADD_VEC_SFP16(r2,r3);
    r4 = ADD_VEC_SFP16(r4,r5);
    r6 = ADD_VEC_SFP16(r6,r7);
    r8 = ADD_VEC_SFP16(r8,r9);
    rA = ADD_VEC_SFP16(rA,rB);

    r0 = ADD_VEC_SFP16(r0,r2);
    r4 = ADD_VEC_SFP16(r4,r6);
    r8 = ADD_VEC_SFP16(r8,rA);

    r0 = ADD_VEC_SFP16(r0,r4);
    r0 = ADD_VEC_SFP16(r0,r8);

    fp16_half out = 0;
    FP16_SCALAR_TYPE temp = r0;
    out += ((fp16_half*)&temp)[0];

    return out;
}

fp16_half test_fp16_scalar_VEC_48( int instr_per_loop, int EventSet, FILE *fp ){

    volatile FP16_SCALAR_TYPE r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,rA,rB,rC,rD,rE,rF;
    double values = 0.0;
    long long iterValues = 0;
    int iter;
    for (iter=0; iter<ITERS; ++iter) {

        /* Generate starting data */
        r0 = SET_VEC_SFP16(0.01);
        r1 = SET_VEC_SFP16(0.02);
        r2 = SET_VEC_SFP16(0.03);
        r3 = SET_VEC_SFP16(0.04);
        r4 = SET_VEC_SFP16(0.05);
        r5 = SET_VEC_SFP16(0.06);
        r6 = SET_VEC_SFP16(0.07);
        r7 = SET_VEC_SFP16(0.08);
        r8 = SET_VEC_SFP16(0.09);
        r9 = SET_VEC_SFP16(0.10);
        rA = SET_VEC_SFP16(0.11);
        rB = SET_VEC_SFP16(0.12);
        rC = SET_VEC_SFP16(0.13);
        rD = SET_VEC_SFP16(0.14);
        rE = SET_VEC_SFP16(0.15);
        rF = SET_VEC_SFP16(0.16);

        /* Start PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_start( EventSet );
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_start() failed: %d.\n", retval);
                return retval;
            }
        }

        /* The performance critical part */
        r0 = MUL_VEC_SFP16(r0,rC);
        r1 = ADD_VEC_SFP16(r1,rD);
        r2 = MUL_VEC_SFP16(r2,rE);
        r3 = ADD_VEC_SFP16(r3,rF);
        r4 = MUL_VEC_SFP16(r4,rC);
        r5 = ADD_VEC_SFP16(r5,rD);
        r6 = MUL_VEC_SFP16(r6,rE);
        r7 = ADD_VEC_SFP16(r7,rF);
        r8 = MUL_VEC_SFP16(r8,rC);
        r9 = ADD_VEC_SFP16(r9,rD);
        rA = MUL_VEC_SFP16(rA,rE);
        rB = ADD_VEC_SFP16(rB,rF);

        r0 = ADD_VEC_SFP16(r0,rF);
        r1 = MUL_VEC_SFP16(r1,rE);
        r2 = ADD_VEC_SFP16(r2,rD);
        r3 = MUL_VEC_SFP16(r3,rC);
        r4 = ADD_VEC_SFP16(r4,rF);
        r5 = MUL_VEC_SFP16(r5,rE);
        r6 = ADD_VEC_SFP16(r6,rD);
        r7 = MUL_VEC_SFP16(r7,rC);
        r8 = ADD_VEC_SFP16(r8,rF);
        r9 = MUL_VEC_SFP16(r9,rE);
        rA = ADD_VEC_SFP16(rA,rD);
        rB = MUL_VEC_SFP16(rB,rC);

        r0 = MUL_VEC_SFP16(r0,rC);
        r1 = ADD_VEC_SFP16(r1,rD);
        r2 = MUL_VEC_SFP16(r2,rE);
        r3 = ADD_VEC_SFP16(r3,rF);
        r4 = MUL_VEC_SFP16(r4,rC);
        r5 = ADD_VEC_SFP16(r5,rD);
        r6 = MUL_VEC_SFP16(r6,rE);
        r7 = ADD_VEC_SFP16(r7,rF);
        r8 = MUL_VEC_SFP16(r8,rC);
        r9 = ADD_VEC_SFP16(r9,rD);
        rA = MUL_VEC_SFP16(rA,rE);
        rB = ADD_VEC_SFP16(rB,rF);

        r0 = ADD_VEC_SFP16(r0,rF);
        r1 = MUL_VEC_SFP16(r1,rE);
        r2 = ADD_VEC_SFP16(r2,rD);
        r3 = MUL_VEC_SFP16(r3,rC);
        r4 = ADD_VEC_SFP16(r4,rF);
        r5 = MUL_VEC_SFP16(r5,rE);
        r6 = ADD_VEC_SFP16(r6,rD);
        r7 = MUL_VEC_SFP16(r7,rC);
        r8 = ADD_VEC_SFP16(r8,rF);
        r9 = MUL_VEC_SFP16(r9,rE);
        rA = ADD_VEC_SFP16(rA,rD);
        rB = MUL_VEC_SFP16(rB,rC);

        /* Stop PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_stop(EventSet, &iterValues);
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_stop() failed: %d.\n", retval);
                return retval;
            }
        }

        values += iterValues;

    } // end of ITERS

    values /= ITERS;

    if ( NULL != fp ) {
        papi_print(instr_per_loop, fp, values);
    }

    /* Use data so that compiler does not eliminate it when using -O2 */
    r0 = ADD_VEC_SFP16(r0,r1);
    r2 = ADD_VEC_SFP16(r2,r3);
    r4 = ADD_VEC_SFP16(r4,r5);
    r6 = ADD_VEC_SFP16(r6,r7);
    r8 = ADD_VEC_SFP16(r8,r9);
    rA = ADD_VEC_SFP16(rA,rB);

    r0 = ADD_VEC_SFP16(r0,r2);
    r4 = ADD_VEC_SFP16(r4,r6);
    r8 = ADD_VEC_SFP16(r8,rA);

    r0 = ADD_VEC_SFP16(r0,r4);
    r0 = ADD_VEC_SFP16(r0,r8);

    fp16_half out = 0;
    FP16_SCALAR_TYPE temp = r0;
    out += ((fp16_half*)&temp)[0];

    return out;
}

fp16_half test_fp16_scalar_VEC_96( int instr_per_loop, int EventSet, FILE *fp ){

    volatile FP16_SCALAR_TYPE r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,rA,rB,rC,rD,rE,rF;
    double values = 0.0;
    long long iterValues = 0;
    int iter;
    for (iter=0; iter<ITERS; ++iter) {

        /* Generate starting data */
        r0 = SET_VEC_SFP16(0.01);
        r1 = SET_VEC_SFP16(0.02);
        r2 = SET_VEC_SFP16(0.03);
        r3 = SET_VEC_SFP16(0.04);
        r4 = SET_VEC_SFP16(0.05);
        r5 = SET_VEC_SFP16(0.06);
        r6 = SET_VEC_SFP16(0.07);
        r7 = SET_VEC_SFP16(0.08);
        r8 = SET_VEC_SFP16(0.09);
        r9 = SET_VEC_SFP16(0.10);
        rA = SET_VEC_SFP16(0.11);
        rB = SET_VEC_SFP16(0.12);
        rC = SET_VEC_SFP16(0.13);
        rD = SET_VEC_SFP16(0.14);
        rE = SET_VEC_SFP16(0.15);
        rF = SET_VEC_SFP16(0.16);

        /* Start PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_start( EventSet );
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_start() failed: %d.\n", retval);
                return retval;
            }
        }

        /* The performance critical part */
        r0 = MUL_VEC_SFP16(r0,rC);
        r1 = ADD_VEC_SFP16(r1,rD);
        r2 = MUL_VEC_SFP16(r2,rE);
        r3 = ADD_VEC_SFP16(r3,rF);
        r4 = MUL_VEC_SFP16(r4,rC);
        r5 = ADD_VEC_SFP16(r5,rD);
        r6 = MUL_VEC_SFP16(r6,rE);
        r7 = ADD_VEC_SFP16(r7,rF);
        r8 = MUL_VEC_SFP16(r8,rC);
        r9 = ADD_VEC_SFP16(r9,rD);
        rA = MUL_VEC_SFP16(rA,rE);
        rB = ADD_VEC_SFP16(rB,rF);

        r0 = ADD_VEC_SFP16(r0,rF);
        r1 = MUL_VEC_SFP16(r1,rE);
        r2 = ADD_VEC_SFP16(r2,rD);
        r3 = MUL_VEC_SFP16(r3,rC);
        r4 = ADD_VEC_SFP16(r4,rF);
        r5 = MUL_VEC_SFP16(r5,rE);
        r6 = ADD_VEC_SFP16(r6,rD);
        r7 = MUL_VEC_SFP16(r7,rC);
        r8 = ADD_VEC_SFP16(r8,rF);
        r9 = MUL_VEC_SFP16(r9,rE);
        rA = ADD_VEC_SFP16(rA,rD);
        rB = MUL_VEC_SFP16(rB,rC);

        r0 = MUL_VEC_SFP16(r0,rC);
        r1 = ADD_VEC_SFP16(r1,rD);
        r2 = MUL_VEC_SFP16(r2,rE);
        r3 = ADD_VEC_SFP16(r3,rF);
        r4 = MUL_VEC_SFP16(r4,rC);
        r5 = ADD_VEC_SFP16(r5,rD);
        r6 = MUL_VEC_SFP16(r6,rE);
        r7 = ADD_VEC_SFP16(r7,rF);
        r8 = MUL_VEC_SFP16(r8,rC);
        r9 = ADD_VEC_SFP16(r9,rD);
        rA = MUL_VEC_SFP16(rA,rE);
        rB = ADD_VEC_SFP16(rB,rF);

        r0 = ADD_VEC_SFP16(r0,rF);
        r1 = MUL_VEC_SFP16(r1,rE);
        r2 = ADD_VEC_SFP16(r2,rD);
        r3 = MUL_VEC_SFP16(r3,rC);
        r4 = ADD_VEC_SFP16(r4,rF);
        r5 = MUL_VEC_SFP16(r5,rE);
        r6 = ADD_VEC_SFP16(r6,rD);
        r7 = MUL_VEC_SFP16(r7,rC);
        r8 = ADD_VEC_SFP16(r8,rF);
        r9 = MUL_VEC_SFP16(r9,rE);
        rA = ADD_VEC_SFP16(rA,rD);
        rB = MUL_VEC_SFP16(rB,rC);

        r0 = MUL_VEC_SFP16(r0,rC);
        r1 = ADD_VEC_SFP16(r1,rD);
        r2 = MUL_VEC_SFP16(r2,rE);
        r3 = ADD_VEC_SFP16(r3,rF);
        r4 = MUL_VEC_SFP16(r4,rC);
        r5 = ADD_VEC_SFP16(r5,rD);
        r6 = MUL_VEC_SFP16(r6,rE);
        r7 = ADD_VEC_SFP16(r7,rF);
        r8 = MUL_VEC_SFP16(r8,rC);
        r9 = ADD_VEC_SFP16(r9,rD);
        rA = MUL_VEC_SFP16(rA,rE);
        rB = ADD_VEC_SFP16(rB,rF);

        r0 = ADD_VEC_SFP16(r0,rF);
        r1 = MUL_VEC_SFP16(r1,rE);
        r2 = ADD_VEC_SFP16(r2,rD);
        r3 = MUL_VEC_SFP16(r3,rC);
        r4 = ADD_VEC_SFP16(r4,rF);
        r5 = MUL_VEC_SFP16(r5,rE);
        r6 = ADD_VEC_SFP16(r6,rD);
        r7 = MUL_VEC_SFP16(r7,rC);
        r8 = ADD_VEC_SFP16(r8,rF);
        r9 = MUL_VEC_SFP16(r9,rE);
        rA = ADD_VEC_SFP16(rA,rD);
        rB = MUL_VEC_SFP16(rB,rC);

        r0 = MUL_VEC_SFP16(r0,rC);
        r1 = ADD_VEC_SFP16(r1,rD);
        r2 = MUL_VEC_SFP16(r2,rE);
        r3 = ADD_VEC_SFP16(r3,rF);
        r4 = MUL_VEC_SFP16(r4,rC);
        r5 = ADD_VEC_SFP16(r5,rD);
        r6 = MUL_VEC_SFP16(r6,rE);
        r7 = ADD_VEC_SFP16(r7,rF);
        r8 = MUL_VEC_SFP16(r8,rC);
        r9 = ADD_VEC_SFP16(r9,rD);
        rA = MUL_VEC_SFP16(rA,rE);
        rB = ADD_VEC_SFP16(rB,rF);

        r0 = ADD_VEC_SFP16(r0,rF);
        r1 = MUL_VEC_SFP16(r1,rE);
        r2 = ADD_VEC_SFP16(r2,rD);
        r3 = MUL_VEC_SFP16(r3,rC);
        r4 = ADD_VEC_SFP16(r4,rF);
        r5 = MUL_VEC_SFP16(r5,rE);
        r6 = ADD_VEC_SFP16(r6,rD);
        r7 = MUL_VEC_SFP16(r7,rC);
        r8 = ADD_VEC_SFP16(r8,rF);
        r9 = MUL_VEC_SFP16(r9,rE);
        rA = ADD_VEC_SFP16(rA,rD);
        rB = MUL_VEC_SFP16(rB,rC);

        /* Stop PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_stop(EventSet, &iterValues);
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_stop() failed: %d.\n", retval);
                return retval;
            }
        }

        values += iterValues;

    } // end of ITERS

    values /= ITERS;

    if ( NULL != fp ) {
        papi_print(instr_per_loop, fp, values);
    }

    /* Use data so that compiler does not eliminate it when using -O2 */
    r0 = ADD_VEC_SFP16(r0,r1);
    r2 = ADD_VEC_SFP16(r2,r3);
    r4 = ADD_VEC_SFP16(r4,r5);
    r6 = ADD_VEC_SFP16(r6,r7);
    r8 = ADD_VEC_SFP16(r8,r9);
    rA = ADD_VEC_SFP16(rA,rB);

    r0 = ADD_VEC_SFP16(r0,r2);
    r4 = ADD_VEC_SFP16(r4,r6);
    r8 = ADD_VEC_SFP16(r8,rA);

    r0 = ADD_VEC_SFP16(r0,r4);
    r0 = ADD_VEC_SFP16(r0,r8);

    fp16_half out = 0;
    FP16_SCALAR_TYPE temp = r0;
    out += ((fp16_half*)&temp)[0];

    return out;
}
#endif /* FP16_AVAIL || AVX512_FP16_AVAIL */

/************************************/
/* Loop unrolling:  24 instructions */
/************************************/
float test_sp_scalar_VEC_24( int instr_per_loop, int EventSet, FILE *fp ){

    volatile SP_SCALAR_TYPE r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,rA,rB,rC,rD,rE,rF;
    double values = 0.0;
    long long iterValues = 0;
    int iter;
    for (iter=0; iter<ITERS; ++iter) {

        /* Generate starting data */
        r0 = SET_VEC_SS(0.01);
        r1 = SET_VEC_SS(0.02);
        r2 = SET_VEC_SS(0.03);
        r3 = SET_VEC_SS(0.04);
        r4 = SET_VEC_SS(0.05);
        r5 = SET_VEC_SS(0.06);
        r6 = SET_VEC_SS(0.07);
        r7 = SET_VEC_SS(0.08);
        r8 = SET_VEC_SS(0.09);
        r9 = SET_VEC_SS(0.10);
        rA = SET_VEC_SS(0.11);
        rB = SET_VEC_SS(0.12);
        rC = SET_VEC_SS(0.13);
        rD = SET_VEC_SS(0.14);
        rE = SET_VEC_SS(0.15);
        rF = SET_VEC_SS(0.16);

        /* Start PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_start( EventSet );
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_start() failed: %d.\n", retval);
                return retval;
            }
        }

        /* The performance critical part */
        r0 = MUL_VEC_SS(r0,rC);
        r1 = ADD_VEC_SS(r1,rD);
        r2 = MUL_VEC_SS(r2,rE);
        r3 = ADD_VEC_SS(r3,rF);
        r4 = MUL_VEC_SS(r4,rC);
        r5 = ADD_VEC_SS(r5,rD);
        r6 = MUL_VEC_SS(r6,rE);
        r7 = ADD_VEC_SS(r7,rF);
        r8 = MUL_VEC_SS(r8,rC);
        r9 = ADD_VEC_SS(r9,rD);
        rA = MUL_VEC_SS(rA,rE);
        rB = ADD_VEC_SS(rB,rF);

        r0 = ADD_VEC_SS(r0,rF);
        r1 = MUL_VEC_SS(r1,rE);
        r2 = ADD_VEC_SS(r2,rD);
        r3 = MUL_VEC_SS(r3,rC);
        r4 = ADD_VEC_SS(r4,rF);
        r5 = MUL_VEC_SS(r5,rE);
        r6 = ADD_VEC_SS(r6,rD);
        r7 = MUL_VEC_SS(r7,rC);
        r8 = ADD_VEC_SS(r8,rF);
        r9 = MUL_VEC_SS(r9,rE);
        rA = ADD_VEC_SS(rA,rD);
        rB = MUL_VEC_SS(rB,rC);

        /* Stop PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_stop(EventSet, &iterValues);
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_stop() failed: %d.\n", retval);
                return retval;
            }
        }

        values += iterValues;

    } // end of ITERS

    values /= ITERS;

    if ( NULL != fp ) {
        papi_print(instr_per_loop, fp, values);
    }

    /* Use data so that compiler does not eliminate it when using -O2 */
    r0 = ADD_VEC_SS(r0,r1);
    r2 = ADD_VEC_SS(r2,r3);
    r4 = ADD_VEC_SS(r4,r5);
    r6 = ADD_VEC_SS(r6,r7);
    r8 = ADD_VEC_SS(r8,r9);
    rA = ADD_VEC_SS(rA,rB);

    r0 = ADD_VEC_SS(r0,r2);
    r4 = ADD_VEC_SS(r4,r6);
    r8 = ADD_VEC_SS(r8,rA);

    r0 = ADD_VEC_SS(r0,r4);
    r0 = ADD_VEC_SS(r0,r8);

    float out = 0;
    SP_SCALAR_TYPE temp = r0;
    out += ((float*)&temp)[0];

    return out;
}

/************************************/
/* Loop unrolling:  48 instructions */
/************************************/
float test_sp_scalar_VEC_48( int instr_per_loop, int EventSet, FILE *fp ){

    volatile SP_SCALAR_TYPE r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,rA,rB,rC,rD,rE,rF;
    double values = 0.0;
    long long iterValues = 0;
    int iter;
    for (iter=0; iter<ITERS; ++iter) {

        /* Generate starting data */
        r0 = SET_VEC_SS(0.01);
        r1 = SET_VEC_SS(0.02);
        r2 = SET_VEC_SS(0.03);
        r3 = SET_VEC_SS(0.04);
        r4 = SET_VEC_SS(0.05);
        r5 = SET_VEC_SS(0.06);
        r6 = SET_VEC_SS(0.07);
        r7 = SET_VEC_SS(0.08);
        r8 = SET_VEC_SS(0.09);
        r9 = SET_VEC_SS(0.10);
        rA = SET_VEC_SS(0.11);
        rB = SET_VEC_SS(0.12);
        rC = SET_VEC_SS(0.13);
        rD = SET_VEC_SS(0.14);
        rE = SET_VEC_SS(0.15);
        rF = SET_VEC_SS(0.16);

        /* Start PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_start( EventSet );
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_start() failed: %d.\n", retval);
                return retval;
            }
        }

        /* The performance critical part */
        r0 = MUL_VEC_SS(r0,rC);
        r1 = ADD_VEC_SS(r1,rD);
        r2 = MUL_VEC_SS(r2,rE);
        r3 = ADD_VEC_SS(r3,rF);
        r4 = MUL_VEC_SS(r4,rC);
        r5 = ADD_VEC_SS(r5,rD);
        r6 = MUL_VEC_SS(r6,rE);
        r7 = ADD_VEC_SS(r7,rF);
        r8 = MUL_VEC_SS(r8,rC);
        r9 = ADD_VEC_SS(r9,rD);
        rA = MUL_VEC_SS(rA,rE);
        rB = ADD_VEC_SS(rB,rF);

        r0 = ADD_VEC_SS(r0,rF);
        r1 = MUL_VEC_SS(r1,rE);
        r2 = ADD_VEC_SS(r2,rD);
        r3 = MUL_VEC_SS(r3,rC);
        r4 = ADD_VEC_SS(r4,rF);
        r5 = MUL_VEC_SS(r5,rE);
        r6 = ADD_VEC_SS(r6,rD);
        r7 = MUL_VEC_SS(r7,rC);
        r8 = ADD_VEC_SS(r8,rF);
        r9 = MUL_VEC_SS(r9,rE);
        rA = ADD_VEC_SS(rA,rD);
        rB = MUL_VEC_SS(rB,rC);

        r0 = MUL_VEC_SS(r0,rC);
        r1 = ADD_VEC_SS(r1,rD);
        r2 = MUL_VEC_SS(r2,rE);
        r3 = ADD_VEC_SS(r3,rF);
        r4 = MUL_VEC_SS(r4,rC);
        r5 = ADD_VEC_SS(r5,rD);
        r6 = MUL_VEC_SS(r6,rE);
        r7 = ADD_VEC_SS(r7,rF);
        r8 = MUL_VEC_SS(r8,rC);
        r9 = ADD_VEC_SS(r9,rD);
        rA = MUL_VEC_SS(rA,rE);
        rB = ADD_VEC_SS(rB,rF);

        r0 = ADD_VEC_SS(r0,rF);
        r1 = MUL_VEC_SS(r1,rE);
        r2 = ADD_VEC_SS(r2,rD);
        r3 = MUL_VEC_SS(r3,rC);
        r4 = ADD_VEC_SS(r4,rF);
        r5 = MUL_VEC_SS(r5,rE);
        r6 = ADD_VEC_SS(r6,rD);
        r7 = MUL_VEC_SS(r7,rC);
        r8 = ADD_VEC_SS(r8,rF);
        r9 = MUL_VEC_SS(r9,rE);
        rA = ADD_VEC_SS(rA,rD);
        rB = MUL_VEC_SS(rB,rC);

        /* Stop PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_stop(EventSet, &iterValues);
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_stop() failed: %d.\n", retval);
                return retval;
            }
        }

        values += iterValues;

    } // end of ITERS

    values /= ITERS;

    if ( NULL != fp ) {
        papi_print(instr_per_loop, fp, values);
    }

    /* Use data so that compiler does not eliminate it when using -O2 */
    r0 = ADD_VEC_SS(r0,r1);
    r2 = ADD_VEC_SS(r2,r3);
    r4 = ADD_VEC_SS(r4,r5);
    r6 = ADD_VEC_SS(r6,r7);
    r8 = ADD_VEC_SS(r8,r9);
    rA = ADD_VEC_SS(rA,rB);

    r0 = ADD_VEC_SS(r0,r2);
    r4 = ADD_VEC_SS(r4,r6);
    r8 = ADD_VEC_SS(r8,rA);

    r0 = ADD_VEC_SS(r0,r4);
    r0 = ADD_VEC_SS(r0,r8);

    float out = 0;
    SP_SCALAR_TYPE temp = r0;
    out += ((float*)&temp)[0];

    return out;
}

/************************************/
/* Loop unrolling:  96 instructions */
/************************************/
float test_sp_scalar_VEC_96( int instr_per_loop, int EventSet, FILE *fp ){

    volatile SP_SCALAR_TYPE r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,rA,rB,rC,rD,rE,rF;
    double values = 0.0;
    long long iterValues = 0;
    int iter;
    for (iter=0; iter<ITERS; ++iter) {

        /* Generate starting data */
        r0 = SET_VEC_SS(0.01);
        r1 = SET_VEC_SS(0.02);
        r2 = SET_VEC_SS(0.03);
        r3 = SET_VEC_SS(0.04);
        r4 = SET_VEC_SS(0.05);
        r5 = SET_VEC_SS(0.06);
        r6 = SET_VEC_SS(0.07);
        r7 = SET_VEC_SS(0.08);
        r8 = SET_VEC_SS(0.09);
        r9 = SET_VEC_SS(0.10);
        rA = SET_VEC_SS(0.11);
        rB = SET_VEC_SS(0.12);
        rC = SET_VEC_SS(0.13);
        rD = SET_VEC_SS(0.14);
        rE = SET_VEC_SS(0.15);
        rF = SET_VEC_SS(0.16);

        /* Start PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_start( EventSet );
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_start() failed: %d.\n", retval);
                return retval;
            }
        }

        /* The performance critical part */
        r0 = MUL_VEC_SS(r0,rC);
        r1 = ADD_VEC_SS(r1,rD);
        r2 = MUL_VEC_SS(r2,rE);
        r3 = ADD_VEC_SS(r3,rF);
        r4 = MUL_VEC_SS(r4,rC);
        r5 = ADD_VEC_SS(r5,rD);
        r6 = MUL_VEC_SS(r6,rE);
        r7 = ADD_VEC_SS(r7,rF);
        r8 = MUL_VEC_SS(r8,rC);
        r9 = ADD_VEC_SS(r9,rD);
        rA = MUL_VEC_SS(rA,rE);
        rB = ADD_VEC_SS(rB,rF);

        r0 = ADD_VEC_SS(r0,rF);
        r1 = MUL_VEC_SS(r1,rE);
        r2 = ADD_VEC_SS(r2,rD);
        r3 = MUL_VEC_SS(r3,rC);
        r4 = ADD_VEC_SS(r4,rF);
        r5 = MUL_VEC_SS(r5,rE);
        r6 = ADD_VEC_SS(r6,rD);
        r7 = MUL_VEC_SS(r7,rC);
        r8 = ADD_VEC_SS(r8,rF);
        r9 = MUL_VEC_SS(r9,rE);
        rA = ADD_VEC_SS(rA,rD);
        rB = MUL_VEC_SS(rB,rC);

        r0 = MUL_VEC_SS(r0,rC);
        r1 = ADD_VEC_SS(r1,rD);
        r2 = MUL_VEC_SS(r2,rE);
        r3 = ADD_VEC_SS(r3,rF);
        r4 = MUL_VEC_SS(r4,rC);
        r5 = ADD_VEC_SS(r5,rD);
        r6 = MUL_VEC_SS(r6,rE);
        r7 = ADD_VEC_SS(r7,rF);
        r8 = MUL_VEC_SS(r8,rC);
        r9 = ADD_VEC_SS(r9,rD);
        rA = MUL_VEC_SS(rA,rE);
        rB = ADD_VEC_SS(rB,rF);

        r0 = ADD_VEC_SS(r0,rF);
        r1 = MUL_VEC_SS(r1,rE);
        r2 = ADD_VEC_SS(r2,rD);
        r3 = MUL_VEC_SS(r3,rC);
        r4 = ADD_VEC_SS(r4,rF);
        r5 = MUL_VEC_SS(r5,rE);
        r6 = ADD_VEC_SS(r6,rD);
        r7 = MUL_VEC_SS(r7,rC);
        r8 = ADD_VEC_SS(r8,rF);
        r9 = MUL_VEC_SS(r9,rE);
        rA = ADD_VEC_SS(rA,rD);
        rB = MUL_VEC_SS(rB,rC);

        r0 = MUL_VEC_SS(r0,rC);
        r1 = ADD_VEC_SS(r1,rD);
        r2 = MUL_VEC_SS(r2,rE);
        r3 = ADD_VEC_SS(r3,rF);
        r4 = MUL_VEC_SS(r4,rC);
        r5 = ADD_VEC_SS(r5,rD);
        r6 = MUL_VEC_SS(r6,rE);
        r7 = ADD_VEC_SS(r7,rF);
        r8 = MUL_VEC_SS(r8,rC);
        r9 = ADD_VEC_SS(r9,rD);
        rA = MUL_VEC_SS(rA,rE);
        rB = ADD_VEC_SS(rB,rF);

        r0 = ADD_VEC_SS(r0,rF);
        r1 = MUL_VEC_SS(r1,rE);
        r2 = ADD_VEC_SS(r2,rD);
        r3 = MUL_VEC_SS(r3,rC);
        r4 = ADD_VEC_SS(r4,rF);
        r5 = MUL_VEC_SS(r5,rE);
        r6 = ADD_VEC_SS(r6,rD);
        r7 = MUL_VEC_SS(r7,rC);
        r8 = ADD_VEC_SS(r8,rF);
        r9 = MUL_VEC_SS(r9,rE);
        rA = ADD_VEC_SS(rA,rD);
        rB = MUL_VEC_SS(rB,rC);

        r0 = MUL_VEC_SS(r0,rC);
        r1 = ADD_VEC_SS(r1,rD);
        r2 = MUL_VEC_SS(r2,rE);
        r3 = ADD_VEC_SS(r3,rF);
        r4 = MUL_VEC_SS(r4,rC);
        r5 = ADD_VEC_SS(r5,rD);
        r6 = MUL_VEC_SS(r6,rE);
        r7 = ADD_VEC_SS(r7,rF);
        r8 = MUL_VEC_SS(r8,rC);
        r9 = ADD_VEC_SS(r9,rD);
        rA = MUL_VEC_SS(rA,rE);
        rB = ADD_VEC_SS(rB,rF);

        r0 = ADD_VEC_SS(r0,rF);
        r1 = MUL_VEC_SS(r1,rE);
        r2 = ADD_VEC_SS(r2,rD);
        r3 = MUL_VEC_SS(r3,rC);
        r4 = ADD_VEC_SS(r4,rF);
        r5 = MUL_VEC_SS(r5,rE);
        r6 = ADD_VEC_SS(r6,rD);
        r7 = MUL_VEC_SS(r7,rC);
        r8 = ADD_VEC_SS(r8,rF);
        r9 = MUL_VEC_SS(r9,rE);
        rA = ADD_VEC_SS(rA,rD);
        rB = MUL_VEC_SS(rB,rC);

        /* Stop PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_stop(EventSet, &iterValues);
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_stop() failed: %d.\n", retval);
                return retval;
            }
        }

        values += iterValues;

    } // end of ITERS

    values /= ITERS;

    if ( NULL != fp ) {
        papi_print(instr_per_loop, fp, values);
    }

    /* Use data so that compiler does not eliminate it when using -O2 */
    r0 = ADD_VEC_SS(r0,r1);
    r2 = ADD_VEC_SS(r2,r3);
    r4 = ADD_VEC_SS(r4,r5);
    r6 = ADD_VEC_SS(r6,r7);
    r8 = ADD_VEC_SS(r8,r9);
    rA = ADD_VEC_SS(rA,rB);

    r0 = ADD_VEC_SS(r0,r2);
    r4 = ADD_VEC_SS(r4,r6);
    r8 = ADD_VEC_SS(r8,rA);

    r0 = ADD_VEC_SS(r0,r4);
    r0 = ADD_VEC_SS(r0,r8);

    float out = 0;
    SP_SCALAR_TYPE temp = r0;
    out += ((float*)&temp)[0];

    return out;
}

/************************************/
/* Loop unrolling:  24 instructions */
/************************************/
double test_dp_scalar_VEC_24( int instr_per_loop, int EventSet, FILE *fp ){

    volatile DP_SCALAR_TYPE r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,rA,rB,rC,rD,rE,rF;
    double values = 0.0;
    long long iterValues = 0;
    int iter;
    for (iter=0; iter<ITERS; ++iter) {

        /* Generate starting data */
        r0 = SET_VEC_SD(0.01);
        r1 = SET_VEC_SD(0.02);
        r2 = SET_VEC_SD(0.03);
        r3 = SET_VEC_SD(0.04);
        r4 = SET_VEC_SD(0.05);
        r5 = SET_VEC_SD(0.06);
        r6 = SET_VEC_SD(0.07);
        r7 = SET_VEC_SD(0.08);
        r8 = SET_VEC_SD(0.09);
        r9 = SET_VEC_SD(0.10);
        rA = SET_VEC_SD(0.11);
        rB = SET_VEC_SD(0.12);
        rC = SET_VEC_SD(0.13);
        rD = SET_VEC_SD(0.14);
        rE = SET_VEC_SD(0.15);
        rF = SET_VEC_SD(0.16);

        /* Start PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_start( EventSet );
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_start() failed: %d.\n", retval);
                return retval;
            }
        }

        /* The performance critical part */
        r0 = MUL_VEC_SD(r0,rC);
        r1 = ADD_VEC_SD(r1,rD);
        r2 = MUL_VEC_SD(r2,rE);
        r3 = ADD_VEC_SD(r3,rF);
        r4 = MUL_VEC_SD(r4,rC);
        r5 = ADD_VEC_SD(r5,rD);
        r6 = MUL_VEC_SD(r6,rE);
        r7 = ADD_VEC_SD(r7,rF);
        r8 = MUL_VEC_SD(r8,rC);
        r9 = ADD_VEC_SD(r9,rD);
        rA = MUL_VEC_SD(rA,rE);
        rB = ADD_VEC_SD(rB,rF);

        r0 = ADD_VEC_SD(r0,rF);
        r1 = MUL_VEC_SD(r1,rE);
        r2 = ADD_VEC_SD(r2,rD);
        r3 = MUL_VEC_SD(r3,rC);
        r4 = ADD_VEC_SD(r4,rF);
        r5 = MUL_VEC_SD(r5,rE);
        r6 = ADD_VEC_SD(r6,rD);
        r7 = MUL_VEC_SD(r7,rC);
        r8 = ADD_VEC_SD(r8,rF);
        r9 = MUL_VEC_SD(r9,rE);
        rA = ADD_VEC_SD(rA,rD);
        rB = MUL_VEC_SD(rB,rC);

        /* Stop PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_stop(EventSet, &iterValues);
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_stop() failed: %d.\n", retval);
                return retval;
            }
        }

        values += iterValues;

    } // end of ITERS

    values /= ITERS;

    if ( NULL != fp ) {
        papi_print(instr_per_loop, fp, values);
    }

    /* Use data so that compiler does not eliminate it when using -O2 */
    r0 = ADD_VEC_SD(r0,r1);
    r2 = ADD_VEC_SD(r2,r3);
    r4 = ADD_VEC_SD(r4,r5);
    r6 = ADD_VEC_SD(r6,r7);
    r8 = ADD_VEC_SD(r8,r9);
    rA = ADD_VEC_SD(rA,rB);

    r0 = ADD_VEC_SD(r0,r2);
    r4 = ADD_VEC_SD(r4,r6);
    r8 = ADD_VEC_SD(r8,rA);

    r0 = ADD_VEC_SD(r0,r4);
    r0 = ADD_VEC_SD(r0,r8);

    double out = 0;
    DP_SCALAR_TYPE temp = r0;
    out += ((double*)&temp)[0];

    return out;
}

/************************************/
/* Loop unrolling:  48 instructions */
/************************************/
double test_dp_scalar_VEC_48( int instr_per_loop, int EventSet, FILE *fp ){

    volatile DP_SCALAR_TYPE r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,rA,rB,rC,rD,rE,rF;
    double values = 0.0;
    long long iterValues = 0;
    int iter;
    for (iter=0; iter<ITERS; ++iter) {

        /* Generate starting data */
        r0 = SET_VEC_SD(0.01);
        r1 = SET_VEC_SD(0.02);
        r2 = SET_VEC_SD(0.03);
        r3 = SET_VEC_SD(0.04);
        r4 = SET_VEC_SD(0.05);
        r5 = SET_VEC_SD(0.06);
        r6 = SET_VEC_SD(0.07);
        r7 = SET_VEC_SD(0.08);
        r8 = SET_VEC_SD(0.09);
        r9 = SET_VEC_SD(0.10);
        rA = SET_VEC_SD(0.11);
        rB = SET_VEC_SD(0.12);
        rC = SET_VEC_SD(0.13);
        rD = SET_VEC_SD(0.14);
        rE = SET_VEC_SD(0.15);
        rF = SET_VEC_SD(0.16);

        /* Start PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_start( EventSet );
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_start() failed: %d.\n", retval);
                return retval;
            }
        }

        /* The performance critical part */
        r0 = MUL_VEC_SD(r0,rC);
        r1 = ADD_VEC_SD(r1,rD);
        r2 = MUL_VEC_SD(r2,rE);
        r3 = ADD_VEC_SD(r3,rF);
        r4 = MUL_VEC_SD(r4,rC);
        r5 = ADD_VEC_SD(r5,rD);
        r6 = MUL_VEC_SD(r6,rE);
        r7 = ADD_VEC_SD(r7,rF);
        r8 = MUL_VEC_SD(r8,rC);
        r9 = ADD_VEC_SD(r9,rD);
        rA = MUL_VEC_SD(rA,rE);
        rB = ADD_VEC_SD(rB,rF);

        r0 = ADD_VEC_SD(r0,rF);
        r1 = MUL_VEC_SD(r1,rE);
        r2 = ADD_VEC_SD(r2,rD);
        r3 = MUL_VEC_SD(r3,rC);
        r4 = ADD_VEC_SD(r4,rF);
        r5 = MUL_VEC_SD(r5,rE);
        r6 = ADD_VEC_SD(r6,rD);
        r7 = MUL_VEC_SD(r7,rC);
        r8 = ADD_VEC_SD(r8,rF);
        r9 = MUL_VEC_SD(r9,rE);
        rA = ADD_VEC_SD(rA,rD);
        rB = MUL_VEC_SD(rB,rC);

        r0 = MUL_VEC_SD(r0,rC);
        r1 = ADD_VEC_SD(r1,rD);
        r2 = MUL_VEC_SD(r2,rE);
        r3 = ADD_VEC_SD(r3,rF);
        r4 = MUL_VEC_SD(r4,rC);
        r5 = ADD_VEC_SD(r5,rD);
        r6 = MUL_VEC_SD(r6,rE);
        r7 = ADD_VEC_SD(r7,rF);
        r8 = MUL_VEC_SD(r8,rC);
        r9 = ADD_VEC_SD(r9,rD);
        rA = MUL_VEC_SD(rA,rE);
        rB = ADD_VEC_SD(rB,rF);

        r0 = ADD_VEC_SD(r0,rF);
        r1 = MUL_VEC_SD(r1,rE);
        r2 = ADD_VEC_SD(r2,rD);
        r3 = MUL_VEC_SD(r3,rC);
        r4 = ADD_VEC_SD(r4,rF);
        r5 = MUL_VEC_SD(r5,rE);
        r6 = ADD_VEC_SD(r6,rD);
        r7 = MUL_VEC_SD(r7,rC);
        r8 = ADD_VEC_SD(r8,rF);
        r9 = MUL_VEC_SD(r9,rE);
        rA = ADD_VEC_SD(rA,rD);
        rB = MUL_VEC_SD(rB,rC);

        /* Stop PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_stop(EventSet, &iterValues);
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_stop() failed: %d.\n", retval);
                return retval;
            }
        }

        values += iterValues;

    } // end of ITERS

    values /= ITERS;

    if ( NULL != fp ) {
        papi_print(instr_per_loop, fp, values);
    }

    /* Use data so that compiler does not eliminate it when using -O2 */
    r0 = ADD_VEC_SD(r0,r1);
    r2 = ADD_VEC_SD(r2,r3);
    r4 = ADD_VEC_SD(r4,r5);
    r6 = ADD_VEC_SD(r6,r7);
    r8 = ADD_VEC_SD(r8,r9);
    rA = ADD_VEC_SD(rA,rB);

    r0 = ADD_VEC_SD(r0,r2);
    r4 = ADD_VEC_SD(r4,r6);
    r8 = ADD_VEC_SD(r8,rA);

    r0 = ADD_VEC_SD(r0,r4);
    r0 = ADD_VEC_SD(r0,r8);

    double out = 0;
    DP_SCALAR_TYPE temp = r0;
    out += ((double*)&temp)[0];

    return out;
}

/************************************/
/* Loop unrolling:  96 instructions */
/************************************/
double test_dp_scalar_VEC_96( int instr_per_loop, int EventSet, FILE *fp ){

    volatile DP_SCALAR_TYPE r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,rA,rB,rC,rD,rE,rF;
    double values = 0.0;
    long long iterValues = 0;
    int iter;
    for (iter=0; iter<ITERS; ++iter) {

        /* Generate starting data */
        r0 = SET_VEC_SD(0.01);
        r1 = SET_VEC_SD(0.02);
        r2 = SET_VEC_SD(0.03);
        r3 = SET_VEC_SD(0.04);
        r4 = SET_VEC_SD(0.05);
        r5 = SET_VEC_SD(0.06);
        r6 = SET_VEC_SD(0.07);
        r7 = SET_VEC_SD(0.08);
        r8 = SET_VEC_SD(0.09);
        r9 = SET_VEC_SD(0.10);
        rA = SET_VEC_SD(0.11);
        rB = SET_VEC_SD(0.12);
        rC = SET_VEC_SD(0.13);
        rD = SET_VEC_SD(0.14);
        rE = SET_VEC_SD(0.15);
        rF = SET_VEC_SD(0.16);

        /* Start PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_start( EventSet );
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_start() failed: %d.\n", retval);
                return retval;
            }
        }

        /* The performance critical part */
        r0 = MUL_VEC_SD(r0,rC);
        r1 = ADD_VEC_SD(r1,rD);
        r2 = MUL_VEC_SD(r2,rE);
        r3 = ADD_VEC_SD(r3,rF);
        r4 = MUL_VEC_SD(r4,rC);
        r5 = ADD_VEC_SD(r5,rD);
        r6 = MUL_VEC_SD(r6,rE);
        r7 = ADD_VEC_SD(r7,rF);
        r8 = MUL_VEC_SD(r8,rC);
        r9 = ADD_VEC_SD(r9,rD);
        rA = MUL_VEC_SD(rA,rE);
        rB = ADD_VEC_SD(rB,rF);

        r0 = ADD_VEC_SD(r0,rF);
        r1 = MUL_VEC_SD(r1,rE);
        r2 = ADD_VEC_SD(r2,rD);
        r3 = MUL_VEC_SD(r3,rC);
        r4 = ADD_VEC_SD(r4,rF);
        r5 = MUL_VEC_SD(r5,rE);
        r6 = ADD_VEC_SD(r6,rD);
        r7 = MUL_VEC_SD(r7,rC);
        r8 = ADD_VEC_SD(r8,rF);
        r9 = MUL_VEC_SD(r9,rE);
        rA = ADD_VEC_SD(rA,rD);
        rB = MUL_VEC_SD(rB,rC);

        r0 = MUL_VEC_SD(r0,rC);
        r1 = ADD_VEC_SD(r1,rD);
        r2 = MUL_VEC_SD(r2,rE);
        r3 = ADD_VEC_SD(r3,rF);
        r4 = MUL_VEC_SD(r4,rC);
        r5 = ADD_VEC_SD(r5,rD);
        r6 = MUL_VEC_SD(r6,rE);
        r7 = ADD_VEC_SD(r7,rF);
        r8 = MUL_VEC_SD(r8,rC);
        r9 = ADD_VEC_SD(r9,rD);
        rA = MUL_VEC_SD(rA,rE);
        rB = ADD_VEC_SD(rB,rF);

        r0 = ADD_VEC_SD(r0,rF);
        r1 = MUL_VEC_SD(r1,rE);
        r2 = ADD_VEC_SD(r2,rD);
        r3 = MUL_VEC_SD(r3,rC);
        r4 = ADD_VEC_SD(r4,rF);
        r5 = MUL_VEC_SD(r5,rE);
        r6 = ADD_VEC_SD(r6,rD);
        r7 = MUL_VEC_SD(r7,rC);
        r8 = ADD_VEC_SD(r8,rF);
        r9 = MUL_VEC_SD(r9,rE);
        rA = ADD_VEC_SD(rA,rD);
        rB = MUL_VEC_SD(rB,rC);

        r0 = MUL_VEC_SD(r0,rC);
        r1 = ADD_VEC_SD(r1,rD);
        r2 = MUL_VEC_SD(r2,rE);
        r3 = ADD_VEC_SD(r3,rF);
        r4 = MUL_VEC_SD(r4,rC);
        r5 = ADD_VEC_SD(r5,rD);
        r6 = MUL_VEC_SD(r6,rE);
        r7 = ADD_VEC_SD(r7,rF);
        r8 = MUL_VEC_SD(r8,rC);
        r9 = ADD_VEC_SD(r9,rD);
        rA = MUL_VEC_SD(rA,rE);
        rB = ADD_VEC_SD(rB,rF);

        r0 = ADD_VEC_SD(r0,rF);
        r1 = MUL_VEC_SD(r1,rE);
        r2 = ADD_VEC_SD(r2,rD);
        r3 = MUL_VEC_SD(r3,rC);
        r4 = ADD_VEC_SD(r4,rF);
        r5 = MUL_VEC_SD(r5,rE);
        r6 = ADD_VEC_SD(r6,rD);
        r7 = MUL_VEC_SD(r7,rC);
        r8 = ADD_VEC_SD(r8,rF);
        r9 = MUL_VEC_SD(r9,rE);
        rA = ADD_VEC_SD(rA,rD);
        rB = MUL_VEC_SD(rB,rC);

        r0 = MUL_VEC_SD(r0,rC);
        r1 = ADD_VEC_SD(r1,rD);
        r2 = MUL_VEC_SD(r2,rE);
        r3 = ADD_VEC_SD(r3,rF);
        r4 = MUL_VEC_SD(r4,rC);
        r5 = ADD_VEC_SD(r5,rD);
        r6 = MUL_VEC_SD(r6,rE);
        r7 = ADD_VEC_SD(r7,rF);
        r8 = MUL_VEC_SD(r8,rC);
        r9 = ADD_VEC_SD(r9,rD);
        rA = MUL_VEC_SD(rA,rE);
        rB = ADD_VEC_SD(rB,rF);

        r0 = ADD_VEC_SD(r0,rF);
        r1 = MUL_VEC_SD(r1,rE);
        r2 = ADD_VEC_SD(r2,rD);
        r3 = MUL_VEC_SD(r3,rC);
        r4 = ADD_VEC_SD(r4,rF);
        r5 = MUL_VEC_SD(r5,rE);
        r6 = ADD_VEC_SD(r6,rD);
        r7 = MUL_VEC_SD(r7,rC);
        r8 = ADD_VEC_SD(r8,rF);
        r9 = MUL_VEC_SD(r9,rE);
        rA = ADD_VEC_SD(rA,rD);
        rB = MUL_VEC_SD(rB,rC);

        /* Stop PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_stop(EventSet, &iterValues);
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_stop() failed: %d.\n", retval);
                return retval;
            }
        }

        values += iterValues;

    } // end of ITERS

    values /= ITERS;

    if ( NULL != fp ) {
        papi_print(instr_per_loop, fp, values);
    }

    /* Use data so that compiler does not eliminate it when using -O2 */
    r0 = ADD_VEC_SD(r0,r1);
    r2 = ADD_VEC_SD(r2,r3);
    r4 = ADD_VEC_SD(r4,r5);
    r6 = ADD_VEC_SD(r6,r7);
    r8 = ADD_VEC_SD(r8,r9);
    rA = ADD_VEC_SD(rA,rB);

    r0 = ADD_VEC_SD(r0,r2);
    r4 = ADD_VEC_SD(r4,r6);
    r8 = ADD_VEC_SD(r8,rA);

    r0 = ADD_VEC_SD(r0,r4);
    r0 = ADD_VEC_SD(r0,r8);

    double out = 0;
    DP_SCALAR_TYPE temp = r0;
    out += ((double*)&temp)[0];

    return out;
}

#if defined(FP16_AVAIL) || defined(AVX512_FP16_AVAIL)
fp16_half test_fp16_scalar_VEC_FMA_12( int instr_per_loop, int EventSet, FILE *fp ){

    volatile FP16_SCALAR_TYPE r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,rA,rB,rC,rD,rE,rF;
    double values = 0.0;
    long long iterValues = 0;
    int iter;
    for (iter=0; iter<ITERS; ++iter) {

        /* Generate starting data */
        r0 = SET_VEC_SFP16(0.01);
        r1 = SET_VEC_SFP16(0.02);
        r2 = SET_VEC_SFP16(0.03);
        r3 = SET_VEC_SFP16(0.04);
        r4 = SET_VEC_SFP16(0.05);
        r5 = SET_VEC_SFP16(0.06);
        r6 = SET_VEC_SFP16(0.07);
        r7 = SET_VEC_SFP16(0.08);
        r8 = SET_VEC_SFP16(0.09);
        r9 = SET_VEC_SFP16(0.10);
        rA = SET_VEC_SFP16(0.11);
        rB = SET_VEC_SFP16(0.12);
        rC = SET_VEC_SFP16(0.13);
        rD = SET_VEC_SFP16(0.14);
        rE = SET_VEC_SFP16(0.15);
        rF = SET_VEC_SFP16(0.16);

        /* Start PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_start( EventSet );
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_start() failed: %d.\n", retval);
                return retval;
            }
        }

        /* The performance critical part */
        FMA_VEC_SFP16(r0,r0,r7,r9);
        FMA_VEC_SFP16(r1,r1,r8,rA);
        FMA_VEC_SFP16(r2,r2,r9,rB);
        FMA_VEC_SFP16(r3,r3,rA,rC);
        FMA_VEC_SFP16(r4,r4,rB,rD);
        FMA_VEC_SFP16(r5,r5,rC,rE);

        FMA_VEC_SFP16(r0,r0,rD,rF);
        FMA_VEC_SFP16(r1,r1,rC,rE);
        FMA_VEC_SFP16(r2,r2,rB,rD);
        FMA_VEC_SFP16(r3,r3,rA,rC);
        FMA_VEC_SFP16(r4,r4,r9,rB);
        FMA_VEC_SFP16(r5,r5,r8,rA);

        /* Stop PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_stop(EventSet, &iterValues);
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_stop() failed: %d.\n", retval);
                return retval;
            }
        }

        values += iterValues;

    } // end of ITERS

    values /= ITERS;

    if ( NULL != fp ) {
        papi_print(instr_per_loop, fp, values);
    }

    /* Use data so that compiler does not eliminate it when using -O2 */
    r0 = ADD_VEC_SFP16(r0,r1);
    r2 = ADD_VEC_SFP16(r2,r3);
    r4 = ADD_VEC_SFP16(r4,r5);

    r0 = ADD_VEC_SFP16(r0,r6);
    r2 = ADD_VEC_SFP16(r2,r4);

    r0 = ADD_VEC_SFP16(r0,r2);

    fp16_half out = 0;
    FP16_SCALAR_TYPE temp = r0;
    out += ((fp16_half*)&temp)[0];

    return out;
}

fp16_half test_fp16_scalar_VEC_FMA_24( int instr_per_loop, int EventSet, FILE *fp ){

    volatile FP16_SCALAR_TYPE r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,rA,rB,rC,rD,rE,rF;
    double values = 0.0;
    long long iterValues = 0;
    int iter;
    for (iter=0; iter<ITERS; ++iter) {

        /* Generate starting data */
        r0 = SET_VEC_SFP16(0.01);
        r1 = SET_VEC_SFP16(0.02);
        r2 = SET_VEC_SFP16(0.03);
        r3 = SET_VEC_SFP16(0.04);
        r4 = SET_VEC_SFP16(0.05);
        r5 = SET_VEC_SFP16(0.06);
        r6 = SET_VEC_SFP16(0.07);
        r7 = SET_VEC_SFP16(0.08);
        r8 = SET_VEC_SFP16(0.09);
        r9 = SET_VEC_SFP16(0.10);
        rA = SET_VEC_SFP16(0.11);
        rB = SET_VEC_SFP16(0.12);
        rC = SET_VEC_SFP16(0.13);
        rD = SET_VEC_SFP16(0.14);
        rE = SET_VEC_SFP16(0.15);
        rF = SET_VEC_SFP16(0.16);

        /* Start PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_start( EventSet );
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_start() failed: %d.\n", retval);
                return retval;
            }
        }

        /* The performance critical part */
        FMA_VEC_SFP16(r0,r0,r7,r9);
        FMA_VEC_SFP16(r1,r1,r8,rA);
        FMA_VEC_SFP16(r2,r2,r9,rB);
        FMA_VEC_SFP16(r3,r3,rA,rC);
        FMA_VEC_SFP16(r4,r4,rB,rD);
        FMA_VEC_SFP16(r5,r5,rC,rE);

        FMA_VEC_SFP16(r0,r0,rD,rF);
        FMA_VEC_SFP16(r1,r1,rC,rE);
        FMA_VEC_SFP16(r2,r2,rB,rD);
        FMA_VEC_SFP16(r3,r3,rA,rC);
        FMA_VEC_SFP16(r4,r4,r9,rB);
        FMA_VEC_SFP16(r5,r5,r8,rA);

        FMA_VEC_SFP16(r0,r0,r7,r9);
        FMA_VEC_SFP16(r1,r1,r8,rA);
        FMA_VEC_SFP16(r2,r2,r9,rB);
        FMA_VEC_SFP16(r3,r3,rA,rC);
        FMA_VEC_SFP16(r4,r4,rB,rD);
        FMA_VEC_SFP16(r5,r5,rC,rE);

        FMA_VEC_SFP16(r0,r0,rD,rF);
        FMA_VEC_SFP16(r1,r1,rC,rE);
        FMA_VEC_SFP16(r2,r2,rB,rD);
        FMA_VEC_SFP16(r3,r3,rA,rC);
        FMA_VEC_SFP16(r4,r4,r9,rB);
        FMA_VEC_SFP16(r5,r5,r8,rA);

        /* Stop PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_stop(EventSet, &iterValues);
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_stop() failed: %d.\n", retval);
                return retval;
            }
        }

        values += iterValues;

    } // end of ITERS

    values /= ITERS;

    if ( NULL != fp ) {
        papi_print(instr_per_loop, fp, values);
    }

    /* Use data so that compiler does not eliminate it when using -O2 */
    r0 = ADD_VEC_SFP16(r0,r1);
    r2 = ADD_VEC_SFP16(r2,r3);
    r4 = ADD_VEC_SFP16(r4,r5);

    r0 = ADD_VEC_SFP16(r0,r6);
    r2 = ADD_VEC_SFP16(r2,r4);

    r0 = ADD_VEC_SFP16(r0,r2);

    fp16_half out = 0;
    FP16_SCALAR_TYPE temp = r0;
    out += ((fp16_half*)&temp)[0];

    return out;
}

fp16_half test_fp16_scalar_VEC_FMA_48( int instr_per_loop, int EventSet, FILE *fp ){

    volatile FP16_SCALAR_TYPE r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,rA,rB,rC,rD,rE,rF;
    double values = 0.0;
    long long iterValues = 0;
    int iter;
    for (iter=0; iter<ITERS; ++iter) {

        /* Generate starting data */
        r0 = SET_VEC_SFP16(0.01);
        r1 = SET_VEC_SFP16(0.02);
        r2 = SET_VEC_SFP16(0.03);
        r3 = SET_VEC_SFP16(0.04);
        r4 = SET_VEC_SFP16(0.05);
        r5 = SET_VEC_SFP16(0.06);
        r6 = SET_VEC_SFP16(0.07);
        r7 = SET_VEC_SFP16(0.08);
        r8 = SET_VEC_SFP16(0.09);
        r9 = SET_VEC_SFP16(0.10);
        rA = SET_VEC_SFP16(0.11);
        rB = SET_VEC_SFP16(0.12);
        rC = SET_VEC_SFP16(0.13);
        rD = SET_VEC_SFP16(0.14);
        rE = SET_VEC_SFP16(0.15);
        rF = SET_VEC_SFP16(0.16);

        /* Start PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_start( EventSet );
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_start() failed: %d.\n", retval);
                return retval;
            }
        }

        /* The performance critical part */
        FMA_VEC_SFP16(r0,r0,r7,r9);
        FMA_VEC_SFP16(r1,r1,r8,rA);
        FMA_VEC_SFP16(r2,r2,r9,rB);
        FMA_VEC_SFP16(r3,r3,rA,rC);
        FMA_VEC_SFP16(r4,r4,rB,rD);
        FMA_VEC_SFP16(r5,r5,rC,rE);

        FMA_VEC_SFP16(r0,r0,rD,rF);
        FMA_VEC_SFP16(r1,r1,rC,rE);
        FMA_VEC_SFP16(r2,r2,rB,rD);
        FMA_VEC_SFP16(r3,r3,rA,rC);
        FMA_VEC_SFP16(r4,r4,r9,rB);
        FMA_VEC_SFP16(r5,r5,r8,rA);

        FMA_VEC_SFP16(r0,r0,r7,r9);
        FMA_VEC_SFP16(r1,r1,r8,rA);
        FMA_VEC_SFP16(r2,r2,r9,rB);
        FMA_VEC_SFP16(r3,r3,rA,rC);
        FMA_VEC_SFP16(r4,r4,rB,rD);
        FMA_VEC_SFP16(r5,r5,rC,rE);

        FMA_VEC_SFP16(r0,r0,rD,rF);
        FMA_VEC_SFP16(r1,r1,rC,rE);
        FMA_VEC_SFP16(r2,r2,rB,rD);
        FMA_VEC_SFP16(r3,r3,rA,rC);
        FMA_VEC_SFP16(r4,r4,r9,rB);
        FMA_VEC_SFP16(r5,r5,r8,rA);

        FMA_VEC_SFP16(r0,r0,r7,r9);
        FMA_VEC_SFP16(r1,r1,r8,rA);
        FMA_VEC_SFP16(r2,r2,r9,rB);
        FMA_VEC_SFP16(r3,r3,rA,rC);
        FMA_VEC_SFP16(r4,r4,rB,rD);
        FMA_VEC_SFP16(r5,r5,rC,rE);

        FMA_VEC_SFP16(r0,r0,rD,rF);
        FMA_VEC_SFP16(r1,r1,rC,rE);
        FMA_VEC_SFP16(r2,r2,rB,rD);
        FMA_VEC_SFP16(r3,r3,rA,rC);
        FMA_VEC_SFP16(r4,r4,r9,rB);
        FMA_VEC_SFP16(r5,r5,r8,rA);

        FMA_VEC_SFP16(r0,r0,r7,r9);
        FMA_VEC_SFP16(r1,r1,r8,rA);
        FMA_VEC_SFP16(r2,r2,r9,rB);
        FMA_VEC_SFP16(r3,r3,rA,rC);
        FMA_VEC_SFP16(r4,r4,rB,rD);
        FMA_VEC_SFP16(r5,r5,rC,rE);

        FMA_VEC_SFP16(r0,r0,rD,rF);
        FMA_VEC_SFP16(r1,r1,rC,rE);
        FMA_VEC_SFP16(r2,r2,rB,rD);
        FMA_VEC_SFP16(r3,r3,rA,rC);
        FMA_VEC_SFP16(r4,r4,r9,rB);
        FMA_VEC_SFP16(r5,r5,r8,rA);

        /* Stop PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_stop(EventSet, &iterValues);
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_stop() failed: %d.\n", retval);
                return retval;
            }
        }

        values += iterValues;

    } // end of ITERS

    values /= ITERS;

    if ( NULL != fp ) {
        papi_print(instr_per_loop, fp, values);
    }

    /* Use data so that compiler does not eliminate it when using -O2 */
    r0 = ADD_VEC_SFP16(r0,r1);
    r2 = ADD_VEC_SFP16(r2,r3);
    r4 = ADD_VEC_SFP16(r4,r5);

    r0 = ADD_VEC_SFP16(r0,r6);
    r2 = ADD_VEC_SFP16(r2,r4);

    r0 = ADD_VEC_SFP16(r0,r2);

    fp16_half out = 0;
    FP16_SCALAR_TYPE temp = r0;
    out += ((fp16_half*)&temp)[0];

    return out;
}
#endif /* FP16_AVAIL || AVX512_FP16_AVAIL */

/************************************/
/* Loop unrolling:  12 instructions */
/************************************/
float test_sp_scalar_VEC_FMA_12( int instr_per_loop, int EventSet, FILE *fp ){

    volatile SP_SCALAR_TYPE r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,rA,rB,rC,rD,rE,rF;
    double values = 0.0;
    long long iterValues = 0;
    int iter;
    for (iter=0; iter<ITERS; ++iter) {

        /* Generate starting data */
        r0 = SET_VEC_SS(0.01);
        r1 = SET_VEC_SS(0.02);
        r2 = SET_VEC_SS(0.03);
        r3 = SET_VEC_SS(0.04);
        r4 = SET_VEC_SS(0.05);
        r5 = SET_VEC_SS(0.06);
        r6 = SET_VEC_SS(0.07);
        r7 = SET_VEC_SS(0.08);
        r8 = SET_VEC_SS(0.09);
        r9 = SET_VEC_SS(0.10);
        rA = SET_VEC_SS(0.11);
        rB = SET_VEC_SS(0.12);
        rC = SET_VEC_SS(0.13);
        rD = SET_VEC_SS(0.14);
        rE = SET_VEC_SS(0.15);
        rF = SET_VEC_SS(0.16);

        /* Start PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_start( EventSet );
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_start() failed: %d.\n", retval);
                return retval;
            }
        }

        /* The performance critical part */
        FMA_VEC_SS(r0,r0,r7,r9);
        FMA_VEC_SS(r1,r1,r8,rA);
        FMA_VEC_SS(r2,r2,r9,rB);
        FMA_VEC_SS(r3,r3,rA,rC);
        FMA_VEC_SS(r4,r4,rB,rD);
        FMA_VEC_SS(r5,r5,rC,rE);

        FMA_VEC_SS(r0,r0,rD,rF);
        FMA_VEC_SS(r1,r1,rC,rE);
        FMA_VEC_SS(r2,r2,rB,rD);
        FMA_VEC_SS(r3,r3,rA,rC);
        FMA_VEC_SS(r4,r4,r9,rB);
        FMA_VEC_SS(r5,r5,r8,rA);

        /* Stop PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_stop(EventSet, &iterValues);
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_stop() failed: %d.\n", retval);
                return retval;
            }
        }

        values += iterValues;

    } // end of ITERS

    values /= ITERS;

    if ( NULL != fp ) {
        papi_print(instr_per_loop, fp, values);
    }

    /* Use data so that compiler does not eliminate it when using -O2 */
    r0 = ADD_VEC_SS(r0,r1);
    r2 = ADD_VEC_SS(r2,r3);
    r4 = ADD_VEC_SS(r4,r5);

    r0 = ADD_VEC_SS(r0,r6);
    r2 = ADD_VEC_SS(r2,r4);

    r0 = ADD_VEC_SS(r0,r2);

    float out = 0;
    SP_SCALAR_TYPE temp = r0;
    out += ((float*)&temp)[0];

    return out;
}

/************************************/
/* Loop unrolling:  24 instructions */
/************************************/
float test_sp_scalar_VEC_FMA_24( int instr_per_loop, int EventSet, FILE *fp ){

    volatile SP_SCALAR_TYPE r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,rA,rB,rC,rD,rE,rF;
    double values = 0.0;
    long long iterValues = 0;
    int iter;
    for (iter=0; iter<ITERS; ++iter) {

        /* Generate starting data */
        r0 = SET_VEC_SS(0.01);
        r1 = SET_VEC_SS(0.02);
        r2 = SET_VEC_SS(0.03);
        r3 = SET_VEC_SS(0.04);
        r4 = SET_VEC_SS(0.05);
        r5 = SET_VEC_SS(0.06);
        r6 = SET_VEC_SS(0.07);
        r7 = SET_VEC_SS(0.08);
        r8 = SET_VEC_SS(0.09);
        r9 = SET_VEC_SS(0.10);
        rA = SET_VEC_SS(0.11);
        rB = SET_VEC_SS(0.12);
        rC = SET_VEC_SS(0.13);
        rD = SET_VEC_SS(0.14);
        rE = SET_VEC_SS(0.15);
        rF = SET_VEC_SS(0.16);

        /* Start PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_start( EventSet );
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_start() failed: %d.\n", retval);
                return retval;
            }
        }

        /* The performance critical part */
        FMA_VEC_SS(r0,r0,r7,r9);
        FMA_VEC_SS(r1,r1,r8,rA);
        FMA_VEC_SS(r2,r2,r9,rB);
        FMA_VEC_SS(r3,r3,rA,rC);
        FMA_VEC_SS(r4,r4,rB,rD);
        FMA_VEC_SS(r5,r5,rC,rE);

        FMA_VEC_SS(r0,r0,rD,rF);
        FMA_VEC_SS(r1,r1,rC,rE);
        FMA_VEC_SS(r2,r2,rB,rD);
        FMA_VEC_SS(r3,r3,rA,rC);
        FMA_VEC_SS(r4,r4,r9,rB);
        FMA_VEC_SS(r5,r5,r8,rA);

        FMA_VEC_SS(r0,r0,r7,r9);
        FMA_VEC_SS(r1,r1,r8,rA);
        FMA_VEC_SS(r2,r2,r9,rB);
        FMA_VEC_SS(r3,r3,rA,rC);
        FMA_VEC_SS(r4,r4,rB,rD);
        FMA_VEC_SS(r5,r5,rC,rE);

        FMA_VEC_SS(r0,r0,rD,rF);
        FMA_VEC_SS(r1,r1,rC,rE);
        FMA_VEC_SS(r2,r2,rB,rD);
        FMA_VEC_SS(r3,r3,rA,rC);
        FMA_VEC_SS(r4,r4,r9,rB);
        FMA_VEC_SS(r5,r5,r8,rA);

        /* Stop PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_stop(EventSet, &iterValues);
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_stop() failed: %d.\n", retval);
                return retval;
            }
        }

        values += iterValues;

    } // end of ITERS

    values /= ITERS;

    if ( NULL != fp ) {
        papi_print(instr_per_loop, fp, values);
    }

    /* Use data so that compiler does not eliminate it when using -O2 */
    r0 = ADD_VEC_SS(r0,r1);
    r2 = ADD_VEC_SS(r2,r3);
    r4 = ADD_VEC_SS(r4,r5);

    r0 = ADD_VEC_SS(r0,r6);
    r2 = ADD_VEC_SS(r2,r4);

    r0 = ADD_VEC_SS(r0,r2);

    float out = 0;
    SP_SCALAR_TYPE temp = r0;
    out += ((float*)&temp)[0];

    return out;
}

/************************************/
/* Loop unrolling:  48 instructions */
/************************************/
float test_sp_scalar_VEC_FMA_48( int instr_per_loop, int EventSet, FILE *fp ){

    volatile SP_SCALAR_TYPE r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,rA,rB,rC,rD,rE,rF;
    double values = 0.0;
    long long iterValues = 0;
    int iter;
    for (iter=0; iter<ITERS; ++iter) {

        /* Generate starting data */
        r0 = SET_VEC_SS(0.01);
        r1 = SET_VEC_SS(0.02);
        r2 = SET_VEC_SS(0.03);
        r3 = SET_VEC_SS(0.04);
        r4 = SET_VEC_SS(0.05);
        r5 = SET_VEC_SS(0.06);
        r6 = SET_VEC_SS(0.07);
        r7 = SET_VEC_SS(0.08);
        r8 = SET_VEC_SS(0.09);
        r9 = SET_VEC_SS(0.10);
        rA = SET_VEC_SS(0.11);
        rB = SET_VEC_SS(0.12);
        rC = SET_VEC_SS(0.13);
        rD = SET_VEC_SS(0.14);
        rE = SET_VEC_SS(0.15);
        rF = SET_VEC_SS(0.16);

        /* Start PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_start( EventSet );
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_start() failed: %d.\n", retval);
                return retval;
            }
        }

        /* The performance critical part */
        FMA_VEC_SS(r0,r0,r7,r9);
        FMA_VEC_SS(r1,r1,r8,rA);
        FMA_VEC_SS(r2,r2,r9,rB);
        FMA_VEC_SS(r3,r3,rA,rC);
        FMA_VEC_SS(r4,r4,rB,rD);
        FMA_VEC_SS(r5,r5,rC,rE);

        FMA_VEC_SS(r0,r0,rD,rF);
        FMA_VEC_SS(r1,r1,rC,rE);
        FMA_VEC_SS(r2,r2,rB,rD);
        FMA_VEC_SS(r3,r3,rA,rC);
        FMA_VEC_SS(r4,r4,r9,rB);
        FMA_VEC_SS(r5,r5,r8,rA);

        FMA_VEC_SS(r0,r0,r7,r9);
        FMA_VEC_SS(r1,r1,r8,rA);
        FMA_VEC_SS(r2,r2,r9,rB);
        FMA_VEC_SS(r3,r3,rA,rC);
        FMA_VEC_SS(r4,r4,rB,rD);
        FMA_VEC_SS(r5,r5,rC,rE);

        FMA_VEC_SS(r0,r0,rD,rF);
        FMA_VEC_SS(r1,r1,rC,rE);
        FMA_VEC_SS(r2,r2,rB,rD);
        FMA_VEC_SS(r3,r3,rA,rC);
        FMA_VEC_SS(r4,r4,r9,rB);
        FMA_VEC_SS(r5,r5,r8,rA);

        FMA_VEC_SS(r0,r0,r7,r9);
        FMA_VEC_SS(r1,r1,r8,rA);
        FMA_VEC_SS(r2,r2,r9,rB);
        FMA_VEC_SS(r3,r3,rA,rC);
        FMA_VEC_SS(r4,r4,rB,rD);
        FMA_VEC_SS(r5,r5,rC,rE);

        FMA_VEC_SS(r0,r0,rD,rF);
        FMA_VEC_SS(r1,r1,rC,rE);
        FMA_VEC_SS(r2,r2,rB,rD);
        FMA_VEC_SS(r3,r3,rA,rC);
        FMA_VEC_SS(r4,r4,r9,rB);
        FMA_VEC_SS(r5,r5,r8,rA);

        FMA_VEC_SS(r0,r0,r7,r9);
        FMA_VEC_SS(r1,r1,r8,rA);
        FMA_VEC_SS(r2,r2,r9,rB);
        FMA_VEC_SS(r3,r3,rA,rC);
        FMA_VEC_SS(r4,r4,rB,rD);
        FMA_VEC_SS(r5,r5,rC,rE);

        FMA_VEC_SS(r0,r0,rD,rF);
        FMA_VEC_SS(r1,r1,rC,rE);
        FMA_VEC_SS(r2,r2,rB,rD);
        FMA_VEC_SS(r3,r3,rA,rC);
        FMA_VEC_SS(r4,r4,r9,rB);
        FMA_VEC_SS(r5,r5,r8,rA);

        /* Stop PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_stop(EventSet, &iterValues);
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_stop() failed: %d.\n", retval);
                return retval;
            }
        }

        values += iterValues;

    } // end of ITERS

    values /= ITERS;

    if ( NULL != fp ) {
        papi_print(instr_per_loop, fp, values);
    }

    /* Use data so that compiler does not eliminate it when using -O2 */
    r0 = ADD_VEC_SS(r0,r1);
    r2 = ADD_VEC_SS(r2,r3);
    r4 = ADD_VEC_SS(r4,r5);

    r0 = ADD_VEC_SS(r0,r6);
    r2 = ADD_VEC_SS(r2,r4);

    r0 = ADD_VEC_SS(r0,r2);

    float out = 0;
    SP_SCALAR_TYPE temp = r0;
    out += ((float*)&temp)[0];

    return out;
}

/************************************/
/* Loop unrolling:  12 instructions */
/************************************/
double test_dp_scalar_VEC_FMA_12( int instr_per_loop, int EventSet, FILE *fp ){

    volatile DP_SCALAR_TYPE r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,rA,rB,rC,rD,rE,rF;
    double values = 0.0;
    long long iterValues = 0;
    int iter;
    for (iter=0; iter<ITERS; ++iter) {

        /* Generate starting data */
        r0 = SET_VEC_SD(0.01);
        r1 = SET_VEC_SD(0.02);
        r2 = SET_VEC_SD(0.03);
        r3 = SET_VEC_SD(0.04);
        r4 = SET_VEC_SD(0.05);
        r5 = SET_VEC_SD(0.06);
        r6 = SET_VEC_SD(0.07);
        r7 = SET_VEC_SD(0.08);
        r8 = SET_VEC_SD(0.09);
        r9 = SET_VEC_SD(0.10);
        rA = SET_VEC_SD(0.11);
        rB = SET_VEC_SD(0.12);
        rC = SET_VEC_SD(0.13);
        rD = SET_VEC_SD(0.14);
        rE = SET_VEC_SD(0.15);
        rF = SET_VEC_SD(0.16);

        /* Start PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_start( EventSet );
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_start() failed: %d.\n", retval);
                return retval;
            }
        }

        /* The performance critical part */
        FMA_VEC_SD(r0,r0,r7,r9);
        FMA_VEC_SD(r1,r1,r8,rA);
        FMA_VEC_SD(r2,r2,r9,rB);
        FMA_VEC_SD(r3,r3,rA,rC);
        FMA_VEC_SD(r4,r4,rB,rD);
        FMA_VEC_SD(r5,r5,rC,rE);

        FMA_VEC_SD(r0,r0,rD,rF);
        FMA_VEC_SD(r1,r1,rC,rE);
        FMA_VEC_SD(r2,r2,rB,rD);
        FMA_VEC_SD(r3,r3,rA,rC);
        FMA_VEC_SD(r4,r4,r9,rB);
        FMA_VEC_SD(r5,r5,r8,rA);

        /* Stop PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_stop(EventSet, &iterValues);
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_stop() failed: %d.\n", retval);
                return retval;
            }
        }

        values += iterValues;

    } // end of ITERS

    values /= ITERS;

    if ( NULL != fp ) {
        papi_print(instr_per_loop, fp, values);
    }

    /* Use data so that compiler does not eliminate it when using -O2 */
    r0 = ADD_VEC_SD(r0,r1);
    r2 = ADD_VEC_SD(r2,r3);
    r4 = ADD_VEC_SD(r4,r5);

    r0 = ADD_VEC_SD(r0,r6);
    r2 = ADD_VEC_SD(r2,r4);

    r0 = ADD_VEC_SD(r0,r2);

    double out = 0;
    DP_SCALAR_TYPE temp = r0;
    out += ((double*)&temp)[0];

    return out;
}

/************************************/
/* Loop unrolling:  24 instructions */
/************************************/
double test_dp_scalar_VEC_FMA_24( int instr_per_loop, int EventSet, FILE *fp ){

    volatile DP_SCALAR_TYPE r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,rA,rB,rC,rD,rE,rF;
    double values = 0.0;
    long long iterValues = 0;
    int iter;
    for (iter=0; iter<ITERS; ++iter) {

        /* Generate starting data */
        r0 = SET_VEC_SD(0.01);
        r1 = SET_VEC_SD(0.02);
        r2 = SET_VEC_SD(0.03);
        r3 = SET_VEC_SD(0.04);
        r4 = SET_VEC_SD(0.05);
        r5 = SET_VEC_SD(0.06);
        r6 = SET_VEC_SD(0.07);
        r7 = SET_VEC_SD(0.08);
        r8 = SET_VEC_SD(0.09);
        r9 = SET_VEC_SD(0.10);
        rA = SET_VEC_SD(0.11);
        rB = SET_VEC_SD(0.12);
        rC = SET_VEC_SD(0.13);
        rD = SET_VEC_SD(0.14);
        rE = SET_VEC_SD(0.15);
        rF = SET_VEC_SD(0.16);

        /* Start PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_start( EventSet );
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_start() failed: %d.\n", retval);
                return retval;
            }
        }

        /* The performance critical part */
        FMA_VEC_SD(r0,r0,r7,r9);
        FMA_VEC_SD(r1,r1,r8,rA);
        FMA_VEC_SD(r2,r2,r9,rB);
        FMA_VEC_SD(r3,r3,rA,rC);
        FMA_VEC_SD(r4,r4,rB,rD);
        FMA_VEC_SD(r5,r5,rC,rE);

        FMA_VEC_SD(r0,r0,rD,rF);
        FMA_VEC_SD(r1,r1,rC,rE);
        FMA_VEC_SD(r2,r2,rB,rD);
        FMA_VEC_SD(r3,r3,rA,rC);
        FMA_VEC_SD(r4,r4,r9,rB);
        FMA_VEC_SD(r5,r5,r8,rA);

        FMA_VEC_SD(r0,r0,r7,r9);
        FMA_VEC_SD(r1,r1,r8,rA);
        FMA_VEC_SD(r2,r2,r9,rB);
        FMA_VEC_SD(r3,r3,rA,rC);
        FMA_VEC_SD(r4,r4,rB,rD);
        FMA_VEC_SD(r5,r5,rC,rE);

        FMA_VEC_SD(r0,r0,rD,rF);
        FMA_VEC_SD(r1,r1,rC,rE);
        FMA_VEC_SD(r2,r2,rB,rD);
        FMA_VEC_SD(r3,r3,rA,rC);
        FMA_VEC_SD(r4,r4,r9,rB);
        FMA_VEC_SD(r5,r5,r8,rA);

        /* Stop PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_stop(EventSet, &iterValues);
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_stop() failed: %d.\n", retval);
                return retval;
            }
        }

        values += iterValues;

    } // end of ITERS

    values /= ITERS;

    if ( NULL != fp ) {
        papi_print(instr_per_loop, fp, values);
    }

    /* Use data so that compiler does not eliminate it when using -O2 */
    r0 = ADD_VEC_SD(r0,r1);
    r2 = ADD_VEC_SD(r2,r3);
    r4 = ADD_VEC_SD(r4,r5);

    r0 = ADD_VEC_SD(r0,r6);
    r2 = ADD_VEC_SD(r2,r4);

    r0 = ADD_VEC_SD(r0,r2);

    double out = 0;
    DP_SCALAR_TYPE temp = r0;
    out += ((double*)&temp)[0];

    return out;
}

/************************************/
/* Loop unrolling:  48 instructions */
/************************************/
double test_dp_scalar_VEC_FMA_48( int instr_per_loop, int EventSet, FILE *fp ){

    volatile DP_SCALAR_TYPE r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,rA,rB,rC,rD,rE,rF;
    double values = 0.0;
    long long iterValues = 0;
    int iter;
    for (iter=0; iter<ITERS; ++iter) {

        /* Generate starting data */
        r0 = SET_VEC_SD(0.01);
        r1 = SET_VEC_SD(0.02);
        r2 = SET_VEC_SD(0.03);
        r3 = SET_VEC_SD(0.04);
        r4 = SET_VEC_SD(0.05);
        r5 = SET_VEC_SD(0.06);
        r6 = SET_VEC_SD(0.07);
        r7 = SET_VEC_SD(0.08);
        r8 = SET_VEC_SD(0.09);
        r9 = SET_VEC_SD(0.10);
        rA = SET_VEC_SD(0.11);
        rB = SET_VEC_SD(0.12);
        rC = SET_VEC_SD(0.13);
        rD = SET_VEC_SD(0.14);
        rE = SET_VEC_SD(0.15);
        rF = SET_VEC_SD(0.16);

        /* Start PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_start( EventSet );
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_start() failed: %d.\n", retval);
                return retval;
            }
        }

        /* The performance critical part */
        FMA_VEC_SD(r0,r0,r7,r9);
        FMA_VEC_SD(r1,r1,r8,rA);
        FMA_VEC_SD(r2,r2,r9,rB);
        FMA_VEC_SD(r3,r3,rA,rC);
        FMA_VEC_SD(r4,r4,rB,rD);
        FMA_VEC_SD(r5,r5,rC,rE);

        FMA_VEC_SD(r0,r0,rD,rF);
        FMA_VEC_SD(r1,r1,rC,rE);
        FMA_VEC_SD(r2,r2,rB,rD);
        FMA_VEC_SD(r3,r3,rA,rC);
        FMA_VEC_SD(r4,r4,r9,rB);
        FMA_VEC_SD(r5,r5,r8,rA);

        FMA_VEC_SD(r0,r0,r7,r9);
        FMA_VEC_SD(r1,r1,r8,rA);
        FMA_VEC_SD(r2,r2,r9,rB);
        FMA_VEC_SD(r3,r3,rA,rC);
        FMA_VEC_SD(r4,r4,rB,rD);
        FMA_VEC_SD(r5,r5,rC,rE);

        FMA_VEC_SD(r0,r0,rD,rF);
        FMA_VEC_SD(r1,r1,rC,rE);
        FMA_VEC_SD(r2,r2,rB,rD);
        FMA_VEC_SD(r3,r3,rA,rC);
        FMA_VEC_SD(r4,r4,r9,rB);
        FMA_VEC_SD(r5,r5,r8,rA);

        FMA_VEC_SD(r0,r0,r7,r9);
        FMA_VEC_SD(r1,r1,r8,rA);
        FMA_VEC_SD(r2,r2,r9,rB);
        FMA_VEC_SD(r3,r3,rA,rC);
        FMA_VEC_SD(r4,r4,rB,rD);
        FMA_VEC_SD(r5,r5,rC,rE);

        FMA_VEC_SD(r0,r0,rD,rF);
        FMA_VEC_SD(r1,r1,rC,rE);
        FMA_VEC_SD(r2,r2,rB,rD);
        FMA_VEC_SD(r3,r3,rA,rC);
        FMA_VEC_SD(r4,r4,r9,rB);
        FMA_VEC_SD(r5,r5,r8,rA);

        FMA_VEC_SD(r0,r0,r7,r9);
        FMA_VEC_SD(r1,r1,r8,rA);
        FMA_VEC_SD(r2,r2,r9,rB);
        FMA_VEC_SD(r3,r3,rA,rC);
        FMA_VEC_SD(r4,r4,rB,rD);
        FMA_VEC_SD(r5,r5,rC,rE);

        FMA_VEC_SD(r0,r0,rD,rF);
        FMA_VEC_SD(r1,r1,rC,rE);
        FMA_VEC_SD(r2,r2,rB,rD);
        FMA_VEC_SD(r3,r3,rA,rC);
        FMA_VEC_SD(r4,r4,r9,rB);
        FMA_VEC_SD(r5,r5,r8,rA);

        /* Stop PAPI counters */
        if ( NULL != fp ) {
            int retval = PAPI_stop(EventSet, &iterValues);
            if ( PAPI_OK != retval ) {
                SUBDBG("Scalar Verification: PAPI_stop() failed: %d.\n", retval);
                return retval;
            }
        }

        values += iterValues;

    } // end of ITERS

    values /= ITERS;

    if ( NULL != fp ) {
        papi_print(instr_per_loop, fp, values);
    }

    /* Use data so that compiler does not eliminate it when using -O2 */
    r0 = ADD_VEC_SD(r0,r1);
    r2 = ADD_VEC_SD(r2,r3);
    r4 = ADD_VEC_SD(r4,r5);

    r0 = ADD_VEC_SD(r0,r6);
    r2 = ADD_VEC_SD(r2,r4);

    r0 = ADD_VEC_SD(r0,r2);

    double out = 0;
    DP_SCALAR_TYPE temp = r0;
    out += ((double*)&temp)[0];

    return out;
}
// End of pragma.
