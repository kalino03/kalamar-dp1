function [ber, numBits] = ofdm_16qam(EbNo, maxNumErrs, maxNumBits, varargin)
% OFDM_16QAM  OFDM simulacia pre 16-QAM - v bertool zadajte Function name: ofdm_16qam
[ber, numBits] = ofdm_core(EbNo, maxNumErrs, maxNumBits, 16, varargin{:});
end
